"""Local checks for the version-pinned latency path; no GPU or network."""

import asyncio
from types import SimpleNamespace

from fastapi.testclient import TestClient
import numpy as np
import pytest

from scripts.voxcpm2 import first_audio, patch_runtime as runtime
from voxlab.benchmark import arrival_metrics, summarize
from voxlab.contracts import streaming
from voxlab.gateway import create_app
from voxlab.voice import omni
from voxlab.voice.http_stream import HTTPAudio
from voxlab.voice.settings import TTSSettings


@pytest.mark.parametrize('module', [runtime.SPEECH, runtime.TALKER])
def test_fast_path_is_idempotent_and_rejects_drift(module):
    rules = runtime.FAST_PATH[module]
    original = ''.join(old + '\n' for old, _ in rules)
    updated = runtime.fast_path(module, original)
    assert updated != original and runtime.fast_path(module, updated) == updated
    for old, new in rules:
        assert new in updated
        with pytest.raises(RuntimeError):
            runtime.fast_path(module, original.replace(old, 'drift'))
        with pytest.raises(RuntimeError):
            runtime.fast_path(module, updated + '\n' + old + '\n')


def test_loopback_disables_deflate_without_changing_authorization():
    async def connect(url, **kwargs):
        assert url == 'ws://127.0.0.1:18191/v1/audio/speech/stream'
        assert kwargs['proxy'] is None and kwargs['compression'] is None
        assert {k.lower(): v for k, v in kwargs['additional_headers'].items()} == {
            'authorization': 'Bearer fixture'
        }
        return 'socket'

    assert asyncio.run(omni.connect(TTSSettings(), 'fixture', connect)) == 'socket'


def test_unchanged_streaming_quality_and_capacity():
    config = streaming()
    assert (config['cfg'], config['steps'], config['slots'], config['sample_rate']) == (2.0, 10, 2, 48000)
    assert config['vae_decode_every'] == 3
    assert config['first_vae_patches'] == 1
    assert config['prefill_cfm_graph']
    assert config['reference_transport'] == 'float32-tensor'


@pytest.mark.parametrize('patches', [2, 3])
def test_first_causal_window_is_not_duplicated_or_mutated(patches):
    import torch

    patch = torch.arange(1, 9, dtype=torch.float32).reshape(4, 2)
    storage = torch.empty(24)

    def decode(feat):
        assert feat.shape == (1, 2, 12) and feat.is_contiguous()
        assert torch.count_nonzero(feat[:, :, 4:]) == 0
        return storage.copy_(feat[0].T.flatten())

    talker = SimpleNamespace(_vae_decode_every=3, _audio_emit_every=1, _enable_delayed_audio_copy=False,
                             _device='cpu', _coalesce_audio_d2h=True, _run_vae_decode=decode,
                             tts=SimpleNamespace(audio_vae=SimpleNamespace(decode_chunk_size=2)))
    state = SimpleNamespace(decode_pad=None, pending_vae_latents_gpu=[patch])
    early = first_audio.prefix(talker, state)
    storage.zero_()
    assert state.decode_pad is None and state.pending_vae_latents_gpu[0] is patch
    state.pending_vae_latents_gpu.append(patch + 8)
    assert first_audio.prefix(talker, state) is None
    normal = torch.arange(1, patches * 8 + 1, dtype=torch.float32)
    assert torch.equal(torch.cat([early, first_audio.remaining(state, normal)]), normal)
    assert first_audio.remaining(state, normal) is normal
    state.decode_pad = patch
    state.pending_vae_latents_gpu = [patch]
    assert first_audio.prefix(talker, state) is None


@pytest.mark.parametrize('every,emit,delayed', [(2, 1, False), (3, 2, False), (3, 1, True)])
def test_other_decoder_settings_stay_on_stock_path(every, emit, delayed):
    talker = SimpleNamespace(_vae_decode_every=every, _audio_emit_every=emit, _enable_delayed_audio_copy=delayed)
    state = SimpleNamespace(decode_pad=None, pending_vae_latents_gpu=[object()])
    assert first_audio.prefix(talker, state) is None
    chunk = object()
    assert first_audio.remaining(state, chunk) is chunk


def test_measures_complete_samples_and_distinguishes_quiet_first_block():
    samples = np.zeros(23040, dtype='<i2')
    samples[1:3] = [129, -32768]
    metrics = arrival_metrics(samples, [(5, 40), (15360, 60), (46080, 102)])
    assert metrics == dict(first_audio_ms=40, first_bytes=5, first_480_ms=102, first_active_ms=60,
                           active_offset_ms=0.042)
    quiet = arrival_metrics(samples[:2], [(4, 12)])
    assert quiet['first_active_ms'] is quiet['active_offset_ms'] is quiet['first_480_ms'] is None
    common = dict(rtf=.2, elapsed_ms=300, queue_ms=0, chars_per_second=4)
    report = summarize([dict(**common, **m, variant=v) for v in ['post', 'auto'] for m in [metrics, quiet]])
    for row in report.values():
        assert row['first_audio_ms'] == 26 and row['first_audio_ms_p95'] == 38.6
        assert row['first_480_ms_count'] == row['first_active_ms_count'] == 1
        assert row['first_active_ms'] == 60


@pytest.mark.parametrize('warmup', [True, False])
def test_startup_warmup_drains_only_default_voice_and_returns_slot(monkeypatch, warmup):
    seen = []

    async def generate(self):
        assert self.profile_id is None and self.slot_held
        seen.append(self.text)
        yield b'\0\0'
        yield b'\1\0'
        seen.append('drained')

    monkeypatch.setattr(HTTPAudio, 'generate', generate)
    app = create_app('test', warmup=warmup)
    service = app.state.voices
    with TestClient(app) as client:
        assert (service.warmup_ms is not None) is warmup
        assert len(seen) == (2 if warmup else 0)
        assert service.slots._value == 2 and not service.profiles
        assert client.get('/v1/voice/status').status_code == 401
    assert service.http.is_closed


@pytest.mark.parametrize('failure', ['quiet', 'broken'])
def test_failed_warmup_prevents_readiness_and_releases_resources(monkeypatch, failure):
    async def generate(self):
        yield b'\0\0'
        if failure == 'broken':
            raise RuntimeError('interrupted')

    monkeypatch.setattr(HTTPAudio, 'generate', generate)
    app = create_app('test', warmup=True)
    service = app.state.voices
    with pytest.raises(RuntimeError, match='有效音频|interrupted'):
        with TestClient(app):
            pytest.fail('advertised readiness')
    assert service.warmup_ms is None and service.slots._value == 2
    assert service.http.is_closed
