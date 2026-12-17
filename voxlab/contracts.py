"""Versioned configuration shared by the lab, the gateway and the job browser."""

from functools import cache
import hashlib
import json
from pathlib import Path
import os
import tempfile

from scripts.voxcpm2.model_artifacts import REVISION
from .paths import ROOT
from .voice.settings import TTSSettings

DEPLOY = ROOT / 'scripts/voxcpm2/deploy.yaml'
RATE = 48000
PCM_LIMIT = 20 * 1024**2


def digest(data):
    return hashlib.sha256(data).hexdigest()


def signature(obj):
    return digest(json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode())


def atomic_bytes(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def write_json(path, payload):
    atomic_bytes(path, json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False).encode())


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


@cache
def app_digest():
    paths = [p for base in (ROOT / 'voxlab', ROOT / 'scripts/voxcpm2') for p in base.rglob('*.py')]
    paths.extend([ROOT / 'lab.sh', ROOT / 'requirements-tts-wsl.lock', ROOT / 'requirements-eval.lock'])
    return signature({p.relative_to(ROOT).as_posix(): digest(p.read_bytes()) for p in sorted(paths)})


def check_stage(stage, settings):
    defaults = stage['default_sampling_params']
    size, slots = stage['max_model_len'], stage['max_num_seqs']
    graph = stage['engine_extras']['hf_overrides']['voxcpm2_runtime_config']
    if (
        not 1 <= slots <= 16
        or stage['max_num_batched_tokens'] < slots
        or (graph['enable_unified_decode_graph'] and slots > graph['unified_decode_graph_max_batch_size'])
        or not 0 < settings.max_new_tokens < size
        or not settings.max_new_tokens <= defaults['max_tokens'] <= size
        or settings.sample_rate != RATE
        or settings.max_audio_bytes != PCM_LIMIT
        or settings.tts_chunk_chars <= 0
    ):
        raise ValueError('部署配置与音频、并发或生成长度约束不一致。')
    return {
        'slots': slots,
        'context': size,
        'max_new_tokens': settings.max_new_tokens,
        'chunk_chars': settings.tts_chunk_chars,
        'sample_rate': settings.sample_rate,
        'http_reuse_from': settings.http_reuse_from,
        'vae_decode_every': graph['vae_decode_every'],
        'first_vae_patches': (1 if graph['vae_decode_every'] == 3 and graph['audio_emit_every'] == 1
                              and not graph.get('enable_delayed_audio_copy') else graph['vae_decode_every']),
        'prefill_cfm_graph': bool(graph['enable_unified_decode_graph']),
        'reference_transport': 'float32-tensor',
        'seed': defaults['seed'],
        'cfg': 2.0,
        'steps': 10,
        'mode': 'continuation',
        'lora': False,
    }


@cache
def streaming():
    import yaml
    from .limits import _read_verified

    cfg = json.loads(_read_verified('config.json'))
    if cfg['audio_vae_config']['out_sample_rate'] != RATE or cfg.get('sample_rate', RATE) != RATE:
        raise ValueError('当前权重的采样率与网关不匹配。')
    return check_stage(yaml.safe_load(DEPLOY.read_bytes())['stages'][0], TTSSettings())


def version():
    return {
        'model_revision': REVISION,
        'app_sha256': app_digest(),
        'deployment_sha256': digest(DEPLOY.read_bytes()),
    }


@cache
def native_revision():
    """CLI/UI edits must not invalidate in-progress synthesis and grid searches."""
    names = (
        'experiments.py',
        'lora.py',
        'limits.py',
        'checkpoints.py',
        'search.py',
        'voice/audio.py',
        'voice/protocol.py',
        'voice/reference.py',
        'voice/settings.py',
    )
    return signature({name: digest((ROOT / 'voxlab' / name).read_bytes()) for name in names})


def capabilities():
    return {
        **version(),
        'native': {
            'cfg': '(0,10]',
            'steps': [2, 100],
            'modes': ['continuation', 'reference', 'ref_continuation'],
            'lora_ranks': [4, 8, 16, 32],
            'sample_rate': RATE,
        },
        'streaming': streaming(),
    }


def stream_contract(requested=None):
    effective = streaming()
    for name, value in (requested or {}).items():
        if name not in effective or value != effective[name]:
            raise ValueError(f'流式后端不支持当前 {name} 设置，请使用原生调优。')
    return {**version(), 'backend': 'vllm-omni', 'requested': requested or {}, 'effective': dict(effective)}
