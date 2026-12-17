"""Regression cases for the local VoxCPM2 audit. Only synthetic audio is used."""
from fractions import Fraction
import io
import json
import struct
from types import SimpleNamespace
import wave

import av
from fastapi.testclient import TestClient
import httpx
import numpy as np
import pytest

from scripts.voxcpm2 import patch_runtime, runtime, setup_runtime
from voxlab.errors import AppError
from voxlab.experiments import Plan, Variant, prepare_segments, render, run
from voxlab.gateway import create_app
from voxlab.limits import audio_positions, stream_capacity, token_count
from voxlab.lora import preflight, train
from voxlab.voice import service
from voxlab.voice.audio import normalize_reference
from voxlab.voice.protocol import _tts_sentence_chunks
from voxlab.voice.reference import Reference
from voxlab.voice.settings import MODEL_ID


@pytest.mark.parametrize('seconds', [1.99, 2, 5.28, 29.99, 30, 30.01, 31])
def test_m4a_measures_valid_samples_only(seconds):
    target = io.BytesIO()
    rate = 48000
    with av.open(target, mode='w', format='mp4') as f:
        stream = f.add_stream('aac', rate=rate)
        stream.layout = 'mono'
        t = np.arange(round(seconds * rate)) / rate
        x = (np.sin(2*np.pi*440*t)*0.1).astype(np.float32)
        frame = av.AudioFrame.from_ndarray(x[None], format='fltp', layout='mono')
        frame.sample_rate = rate
        frame.pts, frame.time_base = 0, Fraction(1, rate)
        f.mux(stream.encode(frame))
        f.mux(stream.encode())
    if 2 <= seconds <= 30:
        audio, measured = normalize_reference(target.getvalue())
        assert measured == seconds
        with wave.open(io.BytesIO(audio)) as f:
            assert f.getnframes() == round(seconds*24000)
    else:
        with pytest.raises(AppError) as failure:
            normalize_reference(target.getvalue())
        assert failure.value.code == ('VOICE_AUDIO_DURATION' if seconds < 2 else 'VOICE_AUDIO_LIMIT')


@pytest.mark.parametrize('repair_riff', [True, False])
def test_partial_pcm_not_accepted_even_with_valid_duration(repair_riff):
    b = bytearray(Reference.default().wav[:44+3*24000*2])
    if repair_riff:
        struct.pack_into('<I', b, 4, len(b)-8)
    with pytest.raises(AppError) as exc:
        normalize_reference(bytes(b))
    assert exc.value.code == 'VOICE_WAV_INCOMPLETE'


def test_manifest_aggregates_without_model_load_or_text_disclosure(tmp_path):
    manifest = tmp_path/'train.jsonl'
    (tmp_path/'ok.wav').write_bytes(Reference.default().wav)
    (tmp_path/'invalid.wav').write_bytes(b'bad wav')
    (tmp_path/'short.wav').write_bytes(Reference.default().wav[:144044])
    phrase = '文本不能进入错误报告'
    def item(name):
        return json.dumps({'audio':name, 'text':phrase})
    manifest.write_text('\n'.join([item('ok.wav'),item('invalid.wav'),'',item('short.wav'),
                                    item('../outside.wav'),'{',item('missing.wav')]))
    out = tmp_path/'out'
    out.mkdir()
    with pytest.raises(ValueError) as failure:
        train(out, manifest, True, steps=2, rank=4, lr=1e-4, seed=42)
    message = str(failure.value)
    assert all(f'第 {n} 行' in message for n in (2,4,5,6,7))
    assert '第 1 行' not in message and phrase not in message and not list(out.iterdir())
    manifest.write_text(item('ok.wav'))
    row, = preflight(manifest, True)
    assert row.read(True).seconds == 5.28
    (tmp_path/'ok.wav').write_bytes(b'different')
    with pytest.raises(ValueError, match='第 1 行'):
        row.read(True)


def test_manifest_checks_model_context_before_training(tmp_path, monkeypatch):
    (tmp_path/'ok.wav').write_bytes(Reference.default().wav)
    manifest = tmp_path/'train.jsonl'
    manifest.write_text(json.dumps({'audio':'ok.wav','text':'测试。'}))
    # 4 text tokens + 33 audio positions + 2 delimiters.
    monkeypatch.setattr('voxlab.lora.geometry', lambda: (39, 16000, 2560, 7680))
    assert len(preflight(manifest, True)) == 1
    monkeypatch.setattr('voxlab.lora.geometry', lambda: (38, 16000, 2560, 7680))
    with pytest.raises(ValueError, match='训练长度'):
        preflight(manifest, True)


@pytest.mark.parametrize('end', ['。','！”','？！','，后续内容。'])
def test_limit_punctuation_and_every_append_cut(end):
    text = '测'*80 + end
    full = prepare_segments(text)
    assert all('测' in s and len(s) <= 80 for s in full)
    for i in range(1,81):
        initial, pending = _tts_sentence_chunks(text[:i], max_chars=80)
        chunks, tail = _tts_sentence_chunks(pending+text[i:], max_chars=80)
        pieces = initial+chunks+([tail] if tail else [])
        assert ''.join(pieces)==text and all(len(s)<=80 and s.strip('。！？”') for s in pieces)


def test_impossible_render_fails_before_model_or_wav(tmp_path):
    variant = Variant(name='baseline')
    plan = Plan(prompts=['Hi!'*350], variants=[variant])
    segments = prepare_segments(plan.prompts[0])
    assert len(segments)==350
    with pytest.raises(ValueError, match='20 MiB'):
        render(None, None, segments, variant)
    with pytest.raises(ValueError, match='20 MiB'):
        run(plan, Reference.default(), tmp_path, compare=True)
    assert not list(tmp_path.iterdir())


@pytest.fixture
def gateway(monkeypatch):
    monkeypatch.setattr(service,'local_secret',lambda _: 'fake')
    app = create_app('fixture')
    with TestClient(app,headers={'authorization':'Bearer fixture'}) as c:
        yield c


def enroll(client, text, audio=None):
    return client.post('/v1/voice/profiles', data={'name':'test','reference_text':text,'consent_confirmed':'true'},
                       files={'file':('test.wav',audio or Reference.default().wav,'audio/wav')})


def test_gateway_checks_reference_and_target_before_upstream(gateway, monkeypatch):
    svc = gateway.app.state.voices
    async def unexpected():
        pytest.fail('invalid input reached upstream')
    monkeypatch.setattr(svc, 'authenticated_upstream_key', unexpected)
    assert enroll(gateway,'测试',Reference.default().wav[:144044]).status_code == 422
    response = enroll(gateway,'测'*2100)
    assert response.status_code == 422 and response.json()['code']=='TTS_CONTEXT_LIMIT'
    assert not svc.profiles
    response = enroll(gateway,'测'*960)
    pid = response.json()['profile']['id']
    assert audio_positions(svc.profiles[pid][1].seconds)==33
    assert token_count('测'*960, streaming=True)+33+1+1024 < stream_capacity()
    response = gateway.post('/v1/voice/tts/stream',json={'profile_id':pid,'text':'测'*80})
    assert response.status_code == 422 and response.json()['code']=='TTS_CONTEXT_LIMIT'
    assert svc.slots._value==2


class Split(httpx.AsyncByteStream):
    async def __aiter__(self):
        for block in (b'\x01',b'\x00\x02',b'\x00'):
            yield block


@pytest.mark.parametrize('media,expected', [('application/json',502),('audio/wav',502),('',502),
                                            ('audio/pcm; rate=24000',502), ('audio/pcm; channels=2',502),
                                            ('audio/pcm',200), ('Audio/PCM; rate=48000',200)])
def test_http_pcm_only_and_split_samples(gateway, media, expected):
    async def mock(req):
        if req.url.path == '/v1/models':
            return (httpx.Response(200,json={'data':[{'id':MODEL_ID}]})
                    if 'authorization' in req.headers else httpx.Response(401))
        assert json.loads(req.content)['max_new_tokens']==1024
        return httpx.Response(200,stream=Split(),headers={'content-type':media})
    svc = gateway.app.state.voices
    gateway.portal.call(svc.http.aclose)
    svc.http = httpx.AsyncClient(transport=httpx.MockTransport(mock),trust_env=False)
    res = gateway.post('/v1/voice/tts/stream',json={'text':'测试。'})
    assert res.status_code == expected
    if expected==200:
        assert res.content==b'\x01\x00\x02\x00'
    assert svc.slots._value==2


def test_policy_patches_are_idempotent_and_reject_drift():
    for name, old, new in patch_runtime.CHANGES:
        source = old+'\n'
        first = patch_runtime._rewrite(source,old,new)
        assert first==new+'\n' and patch_runtime._rewrite(first,old,new)==first
        with pytest.raises(RuntimeError):
            patch_runtime._rewrite(source+source,old,new)
        with pytest.raises(RuntimeError):
            patch_runtime._rewrite('unrecognized',old,new)
        if name.endswith('/serving_speech.py'):
            assert ' = 0 ' in new
        elif name.endswith('/serving_speech_stream.py'):
            assert '48000' in new
        else:
            assert 'run_interruptible' in new


def test_idle_worker_checks_signals_and_preserves_explicit_waits():
    from queue import Empty
    calls = []

    class Inbox:
        def get(self, block=True, timeout=None):
            calls.append((block, timeout))
            if len(calls) == 1 or not block:
                raise Empty
            return 'item'

    q = Inbox()
    def run():
        assert q.get() == 'item'
        assert q.get(timeout=2) == 'item'
        with pytest.raises(Empty):
            q.get(block=False)
        raise SystemExit

    with pytest.raises(SystemExit):
        patch_runtime.run_interruptible(SimpleNamespace(input_queue=q, run_busy_loop=run))
    assert calls == [(True, .5), (True, .5), (True, 2), (False, None)]
    assert 'get' not in vars(q)


@pytest.mark.parametrize('stale', [False,True])
def test_setup_uses_live_packages_not_receipt(tmp_path,monkeypatch,stale):
    runtime = tmp_path/'rt'
    (runtime/'state').mkdir(parents=True)
    (runtime/'state/packages-ready.json').write_text('{"fixture":"1"}')
    (tmp_path/'models/VoxCPM2').mkdir(parents=True)
    lock=tmp_path/'versions.lock'
    lock.write_text('fixture==1\n')
    fake = SimpleNamespace(prefix=str(runtime/'venv'),version_info=(3,12),executable='fixture')
    monkeypatch.setattr(setup_runtime,'sys',fake)
    monkeypatch.setattr(setup_runtime,'ROOT',tmp_path)
    monkeypatch.setattr(setup_runtime,'RUNTIME',runtime)
    monkeypatch.setattr(setup_runtime,'LOCK',lock)
    monkeypatch.setattr(setup_runtime,'approved_files',lambda root:{})
    monkeypatch.setattr(setup_runtime,'verify_model',lambda *args:None)
    monkeypatch.setattr('sys.argv',['setup'])
    calls = []
    def version(name):
        return '0' if stale and not any('install' in cmd for cmd in calls) else '1'
    monkeypatch.setattr(setup_runtime.metadata,'version',version)
    monkeypatch.setattr(setup_runtime.subprocess,'run',lambda cmd,**kw:calls.append(cmd))
    monkeypatch.setattr(setup_runtime.subprocess,'check_output',lambda *a,**kw:'fixture==1\n')
    setup_runtime.main()
    assert any('ensurepip' in cmd for cmd in calls)==stale
    assert any('install' in cmd for cmd in calls)==stale
    assert any('check' in cmd for cmd in calls)
    assert json.loads((runtime/'state/packages-ready.json').read_text())=={'fixture':'1'}


@pytest.mark.parametrize('scenario', ['own', 'reused', 'pid_changed', 'old_policy'])
def test_inference_process_ownership(tmp_path, monkeypatch, scenario):
    pid = 2001
    identity = dict(pid=pid, boot_id='same', created_ticks='123', command=['serve', '--allowed-origins'])
    saved = dict(pid=pid, owner='original', identity=identity, authenticated=True, port=18191)
    record = tmp_path/'process.json'
    record.write_text(json.dumps(saved))
    args = SimpleNamespace(action='stop', owner='original', port=18191)
    signals = []
    # Keep all process interaction local to this fixture.
    monkeypatch.setattr(runtime, 'os', SimpleNamespace(
        getpgid=lambda n: n, kill=lambda n, sig: signals.append((n, sig))))
    current = dict(identity, created_ticks='456') if scenario == 'pid_changed' else identity
    monkeypatch.setattr(runtime, 'identity', lambda n: None if signals else current)
    if scenario == 'reused':
        args.owner = 'other'
    if scenario == 'old_policy':
        args.action = 'start'
        monkeypatch.setattr(runtime, 'readiness', lambda *args: 'READY')
    if scenario in ('old_policy', 'pid_changed'):
        error = 'RESTART_REQUIRED' if scenario == 'old_policy' else 'IDENTITY_MISMATCH'
        with pytest.raises(SystemExit, match=error):
            runtime.manage(args, tmp_path, 'test')
    else:
        runtime.manage(args, tmp_path, 'test')
    assert signals == ([(pid, runtime.signal.SIGTERM)] if scenario == 'own' else [])
    assert record.exists() == (scenario != 'own')
