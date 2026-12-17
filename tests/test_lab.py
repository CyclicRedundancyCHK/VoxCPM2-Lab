"""Offline fixtures. Never connect to an installed server or use a personal reference."""
import asyncio
import hashlib
import json
import wave

from fastapi.testclient import TestClient
import httpx
import numpy as np
import pytest

from scripts.voxcpm2.model_artifacts import install_model, verify_model
from scripts.voxcpm2.setup_runtime import REVISION, prepare_model
from voxlab.errors import AppError
from voxlab.experiments import Plan, Variant, prepare_segments, save_wav
from voxlab.gateway import create_app
from voxlab.lora import dataset
from voxlab.listen import write_listening_page
from voxlab.voice.reference import Reference
from voxlab.voice import service
from voxlab.voice.http_stream import HTTPAudio


def test_verified_copy_is_independent_and_refuses_extras(tmp_path):
    origin, target = tmp_path/'src', tmp_path/'model'
    origin.mkdir()
    (origin/'weights').write_bytes(b'abc')
    files = {'weights': {'bytes': 3, 'sha256': hashlib.sha256(b'abc').hexdigest()}}
    install_model(origin, target, files)
    (origin/'weights').write_bytes(b'xyz')
    verify_model(target, files)
    with pytest.raises(ValueError, match='MISMATCH'):
        install_model(origin, target, files)
    verify_model(target, files)
    (target/'sidecar').write_bytes(b'abc')
    with pytest.raises(ValueError, match='Unexpected'):
        verify_model(target, files)
    (target/'sidecar').unlink()
    (target/'weights').write_bytes(b'bad')
    with pytest.raises(ValueError, match='MISMATCH'):
        verify_model(target, files)


def test_first_setup_retries_empty_model_directory(tmp_path, monkeypatch):
    monkeypatch.setenv('HOME', str(tmp_path))
    source = tmp_path / '.cache/huggingface/hub/models--openbmb--VoxCPM2/snapshots' / REVISION
    target = tmp_path / 'models/VoxCPM2'
    files = {'weights': {'bytes': 3, 'sha256': hashlib.sha256(b'abc').hexdigest()}}
    with pytest.raises(SystemExit, match='--model-cache'):
        prepare_model(target, None, files)
    assert not target.exists()
    target.mkdir(parents=True)
    source.mkdir(parents=True)
    (source / 'weights').write_bytes(b'abc')
    prepare_model(target, None, files)
    assert (target / 'weights').read_bytes() == b'abc'
    (target / 'weights').write_bytes(b'bad')
    with pytest.raises(ValueError, match='MISMATCH'):
        prepare_model(target, None, files)
    assert (target / 'weights').read_bytes() == b'bad'


def test_check_consent_before_input():
    with pytest.raises(AppError, match='同意'):
        Reference.from_audio(b'bad', '合成', False)
    with pytest.raises(AppError, match='原文'):
        Reference.from_audio(b'bad', ' ', True)


@pytest.mark.parametrize('options', [{'name':'..'}, {'name':'a/b'}, {'steps':1}, {'steps':2.5},
                                     {'cfg':float('nan')}, {'mode':'unsafe'}, {'step':10}])
def test_variant_inputs(options):
    with pytest.raises(ValueError):
        Variant(**{'name':'good', **options})


def test_pairing_and_segments():
    v = Variant(name='baseline')
    with pytest.raises(ValueError):
        Plan(prompts=['ok'], variants=[v, Variant(name='BASELINE')])
    with pytest.raises(ValueError):
        Plan(prompts=['  '], variants=[v])
    assert prepare_segments('先来看看。Meet Ms. Green at 4 p.m. today.') == [
        '先来看看。', 'Meet Miz Green at 4 p.m. today.']


def test_mono_output_and_clipping(tmp_path):
    p = tmp_path/'speech.wav'
    with pytest.raises(RuntimeError):
        save_wav(p, np.zeros(10))
    with pytest.raises(RuntimeError):
        save_wav(p, np.array([np.nan]))
    info = save_wav(p, np.array([-1.2, .1, -.1, 1.2]))
    with wave.open(str(p)) as f:
        assert f.getparams()[:4] == (1, 2, 48000, 4)
        assert np.frombuffer(f.readframes(4), '<i2').tolist() == [-32767,3277,-3277,32767]
    assert info['clipped_fraction'] == .5


def test_training_manifest(tmp_path):
    with pytest.raises(ValueError, match='授权'):
        dataset(tmp_path/'nonexistent', False)
    root = tmp_path/'corpus'
    root.mkdir()
    manifest = root/'train.jsonl'
    (tmp_path/'outside.wav').write_bytes(b'a')
    manifest.write_text('{"audio":"../outside.wav","text":"abc"}')
    with pytest.raises(ValueError, match='目录'):
        dataset(manifest, True)
    (root/'合成.wav').write_bytes(Reference.default().wav)
    manifest.write_text('{"audio":"合成.wav","text":"abc"}')
    assert dataset(manifest, True) == [(root/'合成.wav', 'abc')]


def test_listening_page_does_not_inline_user_text_or_reference_by_default(tmp_path):
    name = 'clip.wav'
    info = save_wav(tmp_path/name, np.array([0, .5, .25, -.5]))
    text = '合成</script>检验'
    report = {'measurements': [info], 'prompts_sha256': [hashlib.sha256(text.encode()).hexdigest()]}
    write_listening_page(tmp_path, report)
    page = tmp_path/'试听对照.html'
    assert text not in page.read_text()
    write_listening_page(tmp_path, report, [text])
    assert r'合成\u003c/script>检验' in page.read_text()
    (tmp_path/name).write_bytes(b'changed')
    with pytest.raises(ValueError, match='校验'):
        write_listening_page(tmp_path, report)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(service, 'local_secret', lambda name: 'synthetic')
    app = create_app('testing-only')
    with TestClient(app) as c:
        c.headers['authorization'] = 'Bearer testing-only'
        yield c


def enroll(client, consent='true'):
    ref = Reference.default()
    return client.post('/v1/voice/profiles',
        data={'name': 'test', 'reference_text': ref.text, 'consent_confirmed': consent},
        files={'file': ('synthetic.wav', ref.wav, 'audio/wav')})


def test_session_profile_lifetime(client):
    assert client.get('/v1/voice/profiles', headers={'Authorization':'bad'}).status_code == 401
    assert enroll(client, 'false').status_code == 422
    assert client.get('/v1/voice/profiles').json()['profiles'] == []
    response = enroll(client)
    assert response.status_code == 201
    profile = response.json()['profile']
    assert profile['duration_seconds'] == 5.28
    assert client.get('/v1/voice/profiles').json()['profiles'] == [profile]
    assert client.delete('/v1/voice/profiles/'+profile['id']).status_code == 200
    denied = client.post('/v1/voice/tts/stream', json={'text':'测试','profile_id':profile['id']})
    assert denied.status_code == 404


def test_http_boundaries(client):
    assert client.post('/v1/voice/tts/stream', json={'text':'  '}).status_code == 422
    assert client.post('/v1/voice/tts/stream', json={'text':'test', 'path':'bad'}).status_code == 422
    assert client.post('/v1/voice/tts/stream', content=b'x'*262145).status_code == 413


@pytest.mark.parametrize('upstream,expected', [('ok',200), ('empty',502), ('noauth',503), ('wrongmodel',503)])
def test_http_gateway_stream(client, upstream, expected):
    seen = []
    async def fake(req):
        if req.url.path == '/v1/models':
            if upstream != 'noauth' and 'authorization' not in req.headers:
                return httpx.Response(401)
            return httpx.Response(200, json={'data':[{'id':'wrong' if upstream=='wrongmodel' else 'openbmb/VoxCPM2'}]})
        assert req.headers['authorization'] == 'Bearer synthetic'
        item = json.loads(req.content)
        seen.append(item['input'])
        assert item['ref_text'] == Reference.default().text
        assert item['ref_audio'].startswith('data:audio/wav;base64,')
        assert item['max_new_tokens'] == 1024 and 'max_tokens' not in item
        return httpx.Response(200, headers={'Content-Type':'audio/pcm'},
                              content=b'' if upstream=='empty' else b'\x01\x00')
    voices = client.app.state.voices
    client.portal.call(voices.http.aclose)
    voices.http = httpx.AsyncClient(transport=httpx.MockTransport(fake))
    response = client.post('/v1/voice/tts/stream', json={'text':'你好。Meet Dr. Li.'})
    assert response.status_code == expected
    if expected == 200:
        assert response.content == b'\x01\x00'*2
        assert seen == ['你好。', 'Meet Doctor Li.']
    if upstream in ('noauth','wrongmodel'):
        assert not seen
    assert voices.slots._value == 2


def test_http_failure_after_first_pcm_does_not_end_normally(monkeypatch):
    class BrokenStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'\x01\x00'
            raise httpx.ReadError('synthetic interruption')

    async def fake(req):
        if req.url.path == '/v1/models':
            if not req.headers.get('authorization'):
                return httpx.Response(401)
            return httpx.Response(200, json={'data': [{'id': 'openbmb/VoxCPM2'}]})
        return httpx.Response(200, headers={'Content-Type':'audio/pcm'}, stream=BrokenStream())

    async def scenario():
        monkeypatch.setattr(service, 'local_secret', lambda name: 'synthetic')
        voices = service.VoiceService('local', http=httpx.AsyncClient(transport=httpx.MockTransport(fake)))
        actor = voices.authenticate({'authorization': 'Bearer local'})
        audio = HTTPAudio(voices, actor, '测试。')
        try:
            await audio.prepare()
            chunks = audio.chunks()
            assert await anext(chunks) == b'\x01\x00'
            with pytest.raises(RuntimeError, match='interrupted'):
                await anext(chunks)
            assert voices.slots._value == 2 and audio.watcher.done()
        finally:
            await audio.close()
            await voices.close()

    asyncio.run(scenario())
