"""Ownership, protocol and recovery tests. No real signals, server, downloads or GPU."""

import asyncio
from dataclasses import replace
import json
import random
import re
from types import SimpleNamespace as NS

from fastapi.testclient import TestClient
import numpy as np
import pytest
import yaml

from scripts.voxcpm2 import leases, runtime, session_reference, patch_runtime
from voxlab import checkpoints, contracts, catalog, studio
from voxlab.evaluation import error_rate, rank, evaluate
from voxlab.experiments import experiment_key, save_wav, verified_row
from voxlab.gateway import create_app
from voxlab.search import Grid, compare_grid
from voxlab.voice import omni
from voxlab.voice.http_stream import HTTPAudio
from voxlab.voice.service import VoiceService
from voxlab.voice.reference import Reference
from voxlab.voice.settings import TTSSettings


def process(pid):
    return dict(
        pid=pid, boot_id='boot', created_ticks=str(1000 + pid), command=['example', '--allowed-origins']
    )


@pytest.fixture
def engine(tmp_path, monkeypatch):
    current = {i: process(i) for i in (10, 20, 30)}
    signals = []
    parent = [10]
    monkeypatch.setattr(leases, 'getppid', lambda: parent[0])
    monkeypatch.setattr(runtime, 'identity', current.get)
    monkeypatch.setattr(runtime, 'readiness', lambda *a: 'READY')

    def stop(pid, sig):
        assert current.pop(pid) and pid == 30
        signals.append(sig)

    monkeypatch.setattr(runtime, 'os', NS(getpgid=lambda n: n, kill=stop))
    saved = dict(
        **leases.new_record('A', current.get),
        pid=30,
        port=18191,
        identity=current[30],
        authenticated=True,
        contract=contracts.stream_contract(),
        speech_policy=runtime.POLICY,
    )
    record = tmp_path / 'process.json'
    contracts.write_json(record, saved)
    parent[0] = 20

    def action(verb, owner):
        runtime.manage(NS(action=verb, owner=owner, port=18191), tmp_path, 'test')

    return NS(current=current, record=record, signals=signals, saved=saved, action=action)


@pytest.mark.parametrize('first,last', [('A', 'B'), ('B', 'A')])
def test_release_interleavings(engine, first, last):
    for _ in range(2):
        engine.action('start', 'B')
    assert set(contracts.read_json(engine.record)['leases']) == {'A', 'B'}
    engine.action('stop', first)
    engine.action('stop', first)
    engine.action('stop', 'unknown')
    assert not engine.signals and set(contracts.read_json(engine.record)['leases']) == {last}
    engine.action('stop', last)
    assert engine.signals == [runtime.signal.SIGTERM] and not engine.record.exists()


def test_manual_start_pins_temporary(engine):
    engine.action('start', None)
    engine.action('start', 'B')
    for owner in ('A', 'B'):
        engine.action('stop', owner)
    assert not engine.signals and contracts.read_json(engine.record)['persistent']
    engine.action('stop', None)
    assert len(engine.signals) == 1


@pytest.mark.parametrize('event', ['pid_reused', 'died', 'reboot', 'zombie'])
def test_lease_must_match_parent(engine, event):
    engine.action('start', 'B')
    parent = engine.current[10]
    if event == 'died':
        del engine.current[10]
    elif event == 'reboot':
        parent['boot_id'] = 'other'
    elif event == 'zombie':
        parent['command'] = []
    else:
        parent['created_ticks'] = '9999'
    assert 'command' not in contracts.read_json(engine.record)['leases']['A']
    engine.action('stop', 'B')
    assert len(engine.signals) == 1


@pytest.mark.parametrize('same', [False, True])
def test_watch_reaps_only_own_instance(tmp_path, monkeypatch, engine, same):
    monkeypatch.setattr(runtime, 'time', NS(sleep=lambda _: None))
    del engine.current[10]
    runtime.watch(tmp_path, engine.saved['instance'] if same else 'new')
    assert len(engine.signals) == int(same)


def test_drift_requires_restart(engine):
    engine.saved['contract']['deployment_sha256'] = 'changed'
    contracts.write_json(engine.record, engine.saved)
    with pytest.raises(SystemExit, match='RESTART_REQUIRED'):
        engine.action('start', 'B')
    assert set(contracts.read_json(engine.record)['leases']) == {'A'}


@pytest.mark.parametrize(
    'field,value',
    [
        ('max_new_tokens', 2048),
        ('sample_rate', 24000),
        ('tts_chunk_chars', 0),
        ('max_audio_bytes', -1),
        ('max_num_seqs', 3),
        ('max_model_len', 512),
    ],
)
def test_configuration_drift(field, value):
    stage = yaml.safe_load(contracts.DEPLOY.read_bytes())['stages'][0]
    settings = TTSSettings()
    if field in stage:
        stage[field] = value
    else:
        settings = replace(settings, **{field: value})
    with pytest.raises(ValueError):
        contracts.check_stage(stage, settings)


@pytest.mark.parametrize(
    'key,value', [('cfg', 1.6), ('mode', 'reference'), ('steps', 6), ('lora', True), ('seed', 0)]
)
def test_stream_rejects_unimplemented_options(key, value):
    with pytest.raises(ValueError):
        contracts.stream_contract({key: value})


def test_socket_scope_isolation_and_child_revocation():
    calls = []

    @session_reference.reuse
    async def decode(self, ref):
        calls.append(ref)
        return object()

    @session_reference.scoped
    async def handler(gate):
        first = await decode(None, 'clip')
        await asyncio.sleep(0)
        assert first is await decode(None, 'clip')

        async def delayed():
            await gate.wait()
            assert first is not await decode(None, 'clip')

        return first, asyncio.create_task(delayed())

    async def test():
        gate = asyncio.Event()
        a, b = await asyncio.gather(handler(gate), handler(gate))
        assert a[0] is not b[0] and len(calls) == 2
        gate.set()
        await asyncio.gather(a[1], b[1])
        assert len(calls) == 4 and session_reference._current.get() is None

    asyncio.run(test())


def test_socket_cancellation_clears_reference():
    held = []

    @session_reference.scoped
    async def handler():
        s = session_reference._current.get()
        s.key, s.value = 'private', object()
        held.append(s)
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(handler())
    assert held[0].key is held[0].value is None and not held[0].active


def test_pinned_policy_idempotency_and_drift():
    for name, old, new in patch_runtime.CHANGES[:2]:
        _, signature = patch_runtime.SESSION_HOOKS[name]
        source = old + '\n' + signature + '\n'
        after = patch_runtime.apply_policy(name, source, old, new)
        assert after == patch_runtime.apply_policy(name, after, old, new)
        with pytest.raises(RuntimeError):
            patch_runtime.apply_policy(name, old + '\n', old, new)


class Wire:
    def __init__(self, fault):
        self.events = []
        self.sent = []
        self.fault = fault
        self.closed = False

    async def send(self, raw):
        event = json.loads(raw)
        self.sent.append(event['type'])
        rid = event['request_id']
        if event['type'] == 'input.done':
            i = self.sent.count('input.done') - 1
            attrs = dict(request_id=rid, utterance_index=i, sentence_index=0)
            self.events.extend(
                [
                    json.dumps(
                        dict(
                            type='audio.start',
                            format='pcm',
                            sample_rate=48000 if self.fault != 'rate' else 24000,
                            **attrs,
                        )
                    ),
                    b'\x01',
                    b'\x02',
                    json.dumps(
                        dict(
                            type='audio.done',
                            total_bytes=6 if i == 2 and self.fault == 'late' else 2,
                            error=False,
                            **attrs,
                        )
                    ),
                    json.dumps(dict(type='session.done', total_sentences=1, **attrs)),
                ]
            )
        if event['type'] == 'input.cancel':
            self.events = [
                json.dumps(dict(type='speech.cancelled', request_id=rid, cancellation_acknowledged=True))
            ]

    async def recv(self):
        return self.events.pop(0)

    async def close(self):
        self.closed = True


@pytest.mark.parametrize('fault', [None, 'rate', 'late'])
def test_long_http_one_socket_and_cleanup(monkeypatch, fault):
    wires = []

    async def connect(*a, **k):
        wires.append(Wire(fault))
        return wires[-1]

    async def key():
        return 'test'

    monkeypatch.setattr(omni, 'websocket_connect', connect)
    app = create_app('token')
    with TestClient(app, headers={'Authorization': 'Bearer token'}) as c:
        svc = app.state.voices
        monkeypatch.setattr(svc, 'authenticated_upstream_key', key)

        def post():
            return c.post('/v1/voice/tts/stream', json={'text': ('测' * 79 + '。') * 10})

        if fault == 'late':
            with pytest.raises(RuntimeError, match='stream interrupted'):
                post()
        elif fault == 'rate':
            assert post().status_code == 502
        else:
            res = post()
            assert res.content == b'\x01\x02' * 10 and res.headers['x-tts-transport'] == 'session'
            assert wires[0].sent.count('input.done') == 10
        assert len(wires) == 1 and wires[0].closed and wires[0].sent.count('session.config') == 1
        assert wires[0].sent.count('input.cancel') == int(bool(fault))
        assert svc.slots._value == contracts.streaming()['slots']


def test_two_generations_and_corrupt_latest(tmp_path):
    import torch

    for step in (1, 2, 3):
        checkpoints.save(
            tmp_path, {'recipe': {'dataset': 'A'}, 'step': step, 'weights': {'w': torch.tensor([step])}}
        )
    files = checkpoints.candidates(tmp_path)
    assert len(files) == 2 and checkpoints.last(tmp_path, {'dataset': 'A'})['step'] == 3
    files[0].write_bytes(b'torn write')
    assert checkpoints.last(tmp_path, {'dataset': 'A'})['step'] == 2
    with pytest.raises(ValueError, match='语料'):
        checkpoints.last(tmp_path, {'dataset': 'B'})
    files[1].with_suffix('.sha256').unlink()
    with pytest.raises(ValueError, match='完整'):
        checkpoints.last(tmp_path, {'dataset': 'A'})


def test_checkpoint_restores_rng_and_adam(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, 'get_rng_state_all', lambda: [])
    monkeypatch.setattr(torch.cuda, 'set_rng_state_all', lambda _: None)
    shuffle = random.Random(42)

    def sample():
        return shuffle.random(), random.random(), np.random.rand(), torch.rand(1).item()

    model = torch.nn.Linear(2, 1)
    optim = torch.optim.AdamW(model.parameters(), lr=0.001)
    model(torch.ones(2)).sum().backward()
    optim.step()
    state = dict(
        weights={k: t.detach().clone() for k, t in model.named_parameters()},
        optimizer=optim.state_dict(),
        rng=checkpoints.get_rng(shuffle),
    )
    expected = sample()
    other = torch.nn.Linear(2, 1)
    new = torch.optim.AdamW(other.parameters(), lr=0.1)
    checkpoints.restore(state, other, new, shuffle)
    assert sample() == expected
    assert torch.equal(other.weight, model.weight)
    assert new.param_groups[0]['lr'] == 0.001 and new.state[other.weight]['step'].item() == 1


def test_grid_validation_and_holdout(tmp_path):
    grid = Grid(prompts=['春天到了'], cfg=[1.6, 2.0], steps=[6, 10], modes=['reference', 'continuation'])
    plan = grid.plan()
    assert len(plan.variants) == 8 and len(set(v.name for v in plan.variants)) == 8
    with pytest.raises(ValueError):
        grid.model_copy(update={'steps': [10, 10]}).plan()
    with pytest.raises(ValueError):
        grid.model_copy(update={'steps': list(range(2, 32))}).plan()
    (tmp_path / 'input.wav').write_bytes(Reference.default().wav)
    manifest = tmp_path / 'train.jsonl'
    manifest.write_text(json.dumps({'audio': 'input.wav', 'text': plan.prompts[0]}))
    with pytest.raises(ValueError, match='重复'):
        compare_grid(tmp_path, manifest, True, [8], [1e-4], 2, 42, plan, Reference.default())
    assert not (tmp_path / 'search.json').exists()


def test_local_review_and_integrity(tmp_path):
    import torch

    assert error_rate('Ａb １。', 'ab1') == 0 and error_rate('听写', '听') == 0.5
    with pytest.raises(ValueError):
        error_rate('!', '')
    ref = Reference.default()
    row = save_wav(tmp_path / 'ok.wav', np.ones(4800, dtype='float32') * 0.1)
    row.update(variant='v1', rtf=0.34, prompt=1, limit_reached=False)
    text = '仅用于断言'
    contracts.write_json(
        tmp_path / 'report.json',
        dict(
            reference_sha256=ref.digest(),
            prompts_sha256=[contracts.digest(text.encode())],
            measurements=[row],
        ),
    )
    reviewer = NS(embed=lambda _: torch.tensor([1.0, 0.0]), transcribe=lambda _: text)
    data = evaluate(tmp_path, ref, [text], reviewer)
    assert data['ranking'][0]['similarity'] == 1 and text not in (tmp_path / 'quality.json').read_text()
    item = data['items'][0]
    assert rank([dict(item, variant='v2', limit_reached=True, rtf=0.1), item])[0]['variant'] == 'v1'
    (tmp_path / 'ok.wav').write_bytes(b'changed')
    with pytest.raises(ValueError, match='音频'):
        evaluate(tmp_path, ref, [text], reviewer)


def test_studio_only_local_authentic_jobs_and_intact_wav(monkeypatch, tmp_path):
    monkeypatch.setattr(catalog, 'ROOT', tmp_path)
    key = '20261217-110000-tune-abcd'
    root = tmp_path / 'outputs' / key
    root.mkdir(parents=True)
    path = root / 'speech.wav'
    raw = Reference.default().wav
    path.write_bytes(raw)
    sha = contracts.digest(raw)
    row = dict(
        sha256=sha, wav=path.name, variant='demo', prompt=1, repeat=1, seconds=5.28, text='private transcript'
    )
    contracts.write_json(root / 'report.json', {'measurements': [row]})
    with TestClient(studio.create_app(), base_url=studio.URL) as c:
        assert c.get('/api/library').status_code == 403
        assert c.get('/', headers={'host': 'external.invalid'}).status_code == 403
        token = re.search(r'name="session" content="(\w+)"', c.get('/').text)[1]
        c.headers.update({'X-Studio': token})
        assert c.get('/api/library').json()['runs'][0]['id'] == key
        assert 'private transcript' not in c.get('/api/run/' + key).text
        url = '/api/audio/' + key + '/0/' + sha
        assert c.get(url).content == raw
        path.write_bytes(raw[:-1])
        assert c.get(url).status_code == 404
        assert c.post('/api/jobs', json={}, headers={'origin': 'https://external.invalid'}).status_code == 403
        assert (
            c.post('/api/jobs', json={'kind': 'train', 'consent': True, 'manifest': '../file'}).status_code
            == 422
        )
        assert c.post('/api/jobs', json={'kind': 'tune', 'extra': 'unsafe'}).status_code == 422
        grid = {'prompts': ['safe'], 'cfg': [2.0], 'steps': [10]}
        monkeypatch.setattr(c.app.state.jobs.worker, 'submit', lambda *a: None)
        assert c.post('/api/jobs', json={'kind': 'tune', 'grid': grid}).status_code == 202
        assert c.post('/api/jobs', json={'kind': 'tune', 'grid': grid}).status_code == 409


def test_manifest_requires_consent_and_no_symlinks(monkeypatch, tmp_path):
    monkeypatch.setattr(catalog, 'ROOT', tmp_path)
    data = tmp_path / 'data'
    data.mkdir()
    (data / 'train.jsonl').write_text('{}')
    (data / 'link.jsonl').symlink_to(data / 'train.jsonl')
    assert list(catalog.manifests()) == ['train.jsonl']
    job = studio.RequestJob(kind='train', manifest='train.jsonl')
    with pytest.raises(ValueError):
        job.command()
    assert job.model_copy(update={'consent': True}).command()[0] == 'train'


@pytest.mark.parametrize('changed', ['wav', 'record', 'plan', 'none'])
def test_verified_resume_never_accepts_a_changed_item(tmp_path, changed):
    key = experiment_key({'native_sha256': 'v1', 'app_sha256': 'v1'})
    assert key == experiment_key({'native_sha256': 'v1', 'app_sha256': 'ui-edit'})
    wav = tmp_path / 'sample.wav'
    row = save_wav(wav, np.array([0.02, 0.03], dtype='float32'))
    ticket = tmp_path / 'sample.wav.json'
    item = {'key': contracts.signature([key, row]), 'row': row}
    contracts.write_json(ticket, item)
    if changed == 'none':
        assert verified_row(ticket, wav, key) == row
        return
    if changed == 'wav':
        wav.write_bytes(b'wrong wav')
    if changed == 'record':
        item['row']['sha256'] = 'invalid'
        contracts.write_json(ticket, item)
    if changed == 'plan':
        key = experiment_key({'native_sha256': 'v2'})
    with pytest.raises(ValueError, match='损坏'):
        verified_row(ticket, wav, key)


def test_http_rollback_reports_real_setting(monkeypatch):
    app = create_app('token', reuse=False)

    async def key():
        return 'test'

    monkeypatch.setattr(app.state.voices, 'authenticated_upstream_key', key)
    with TestClient(app, headers={'Authorization': 'Bearer token'}) as client:
        status = client.get('/v1/voice/status').json()
        assert status['contract']['effective']['http_reuse_from'] == 0
        assert contracts.stream_contract()['effective']['http_reuse_from'] == 3


@pytest.mark.parametrize('stop', ['delete', 'disconnect'])
def test_revoke_during_long_http_releases_socket_and_slot(monkeypatch, stop):
    wire = Wire(None)

    async def connect(*args, **kwargs):
        return wire

    async def key():
        return 'test'

    async def exercise():
        svc = VoiceService('token')
        monkeypatch.setattr(omni, 'websocket_connect', connect)
        monkeypatch.setattr(svc, 'authenticated_upstream_key', key)
        actor = svc.authenticate({'authorization': 'Bearer token'})
        svc.profiles['id'] = ({}, Reference.default())
        audio = HTTPAudio(svc, actor, ('测' * 79 + '。') * 10, 'id')
        try:
            await audio.prepare()
            chunks = audio.chunks()
            assert await anext(chunks) == b'\x01\x02'
            if stop == 'delete':
                await svc.delete(actor, 'id')
                assert json.loads(wire.events[0])['type'] == 'audio.done'
                with pytest.raises(RuntimeError, match='interrupted'):
                    await anext(chunks)
            else:
                await chunks.aclose()
            assert wire.closed and 'input.cancel' in wire.sent
            assert svc.slots._value == contracts.streaming()['slots']
        finally:
            await audio.close()
            await svc.close()

    asyncio.run(exercise())


def test_dataset_version_checks_text_audio_and_source_lines():
    base = {'digest': b'abc', 'text': '同一句', 'line': 1}

    def version(**changes):
        return checkpoints.dataset_digest([NS(**(base | changes))])

    assert len({version(), version(line=2), version(text='改动'), version(digest=b'xyz')}) == 4
