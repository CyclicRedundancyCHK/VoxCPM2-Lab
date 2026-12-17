"""Read-only catalogue. Only expose report-backed WAVs and approved training sources."""

import json
import re
from functools import lru_cache

from .checkpoints import checksum
from .contracts import digest, read_json, signature, PCM_LIMIT
from .paths import ROOT

RUN = re.compile(r'\d{8}-\d{6}-(synth|tune|compare|train|train-grid|lora-smoke|benchmark)-[a-f0-9]+')
FIELDS = (
    'prompt',
    'repeat',
    'variant',
    'cfg',
    'steps',
    'mode',
    'lora',
    'rtf',
    'seconds',
    'cer',
    'similarity',
    'limit_reached',
    'clipped_fraction',
    'seed',
    'peak_allocated_mib',
    'first_audio_ms',
    'transport',
)


def safe(file, root=None):
    return file.is_relative_to(root or ROOT) and file.resolve() == file and file.is_file()


def record(path):
    if safe(path) and path.stat().st_size <= 32 * 1024**2:
        return cached(path, path.stat().st_mtime_ns, path.stat().st_size)
    return {}


@lru_cache(128)
def cached(path, timestamp, size):
    data = read_json(path)
    if not isinstance(data, dict):
        raise ValueError('报告无效。')
    return data


def identifier(path):
    return path.relative_to(ROOT / 'outputs').as_posix().replace('/', '~')


def locate(key):
    name, *rest = key.split('~')
    m = RUN.fullmatch(name)
    if m and (
        not rest
        or (
            m[1] == 'train-grid'
            and re.fullmatch('trial-[0-9]{2}', rest[0])
            and rest[1:] in ([], ['validation'])
        )
    ):
        folder = ROOT / 'outputs' / name
        folder = folder.joinpath(*rest)
        if folder.resolve() == folder and folder.is_dir():
            return folder
    raise ValueError('找不到实验。')


def folders():
    root = ROOT / 'outputs'
    if root.is_dir() and root.resolve() == root:
        for folder in sorted(root.iterdir(), reverse=True):
            m = RUN.fullmatch(folder.name)
            if m and folder.is_dir() and folder.resolve() == folder:
                if m[1] == 'train-grid':
                    for sub in sorted(folder.glob('trial-[0-9][0-9]')):
                        for d in (sub, sub / 'validation'):
                            if d.is_dir() and d.resolve() == d:
                                yield d
                else:
                    yield folder


def manifests():
    data = ROOT / 'data'
    if not data.is_dir() or data.resolve() != data:
        return {}
    return {f.relative_to(data).as_posix(): f for f in sorted(data.rglob('*.jsonl')) if safe(f, data)}


def losses(folder):
    path = folder / 'loss.jsonl'
    points = []
    if safe(path):
        with path.open() as stream:
            for line in stream:
                if not line.endswith('\n'):
                    break
                item = json.loads(line)
                points.append([int(item['step']), float(item['loss'])])
    stride = max(1, len(points) // 500)
    return points[:-1:stride] + points[-1:]


def library():
    runs, trainings, pending = [], [], []
    ignored = 0
    for folder in folders():
        try:
            report = record(folder / 'report.json')
            key = identifier(folder)
            if report.get('measurements'):
                quality = record(folder / 'quality.json')
                if quality and quality.get('source') != signature(report):
                    quality = {}
                runs.append(
                    dict(
                        id=key,
                        size=len(report['measurements']),
                        quality=bool(quality),
                        seed=report.get('seed'),
                        adapter=report.get('lora_sha256'),
                    )
                )
            elif (t := report or record(folder / 'training.json')) and 'rank' in t:
                training = {
                    k: t.get(k)
                    for k in (
                        'rank',
                        'lr',
                        'steps',
                        'samples',
                        'dataset_sha256',
                        'adapter_sha256',
                        'resumed_from',
                        'peak_allocated_mib',
                    )
                }
                trainings.append(
                    dict(
                        id=key,
                        loss=losses(folder),
                        **training,
                        ready=bool(t.get('reloaded_exact') and safe(folder / 'lora_weights.safetensors')),
                    )
                )
            elif plan := record(folder / 'experiment.json'):
                total = len(plan['variants']) * len(plan['prompts_sha256']) * plan['repeat']
                if plan.get('lora_sha256') and plan.get('warmup'):
                    total *= 2
                pending.append(dict(id=key, total=total, done=len(list((folder / 'rows').glob('*.json')))))
        except (OSError, ValueError, KeyError, TypeError):
            ignored += 1
    return dict(runs=runs, training=trainings, manifests=list(manifests()), pending=pending, ignored=ignored)


def run_detail(key):
    folder = locate(key)
    report = record(folder / 'report.json')
    quality = record(folder / 'quality.json')
    if quality.get('source') != signature(report):
        quality = {}
    rows = quality.get('items') or report.get('measurements')
    if not rows:
        raise ValueError('暂无已完成的样音。')
    items = [
        {k: row[k] for k in FIELDS if k in row} | {'index': i, 'sha': row['sha256']}
        for i, row in enumerate(rows)
    ]
    return dict(
        id=key,
        items=items,
        ranking=quality.get('ranking', []),
        backend=report.get('backend'),
        model=report.get('model_revision'),
    )


def audio(key, index, sha):
    folder = locate(key)
    rows = record(folder / 'report.json').get('measurements', [])
    if not 0 <= index < len(rows):
        raise ValueError('样音不存在。')
    row = rows[index]
    file = folder / row['wav']
    if (
        file.parent != folder
        or not safe(file, folder)
        or file.suffix != '.wav'
        or file.stat().st_size > PCM_LIMIT + 256
        or row['sha256'] != sha
    ):
        raise ValueError('样音路径或版本不匹配。')
    raw = file.read_bytes()
    if digest(raw) != sha or not raw.startswith(b'RIFF') or raw[8:12] != b'WAVE':
        raise ValueError('样音未通过完整性检查。')
    return raw


def adapter_path(key):
    folder = locate(key)
    path = folder / 'lora_weights.safetensors'
    trained = record(folder / 'report.json')
    if (
        not trained.get('reloaded_exact')
        or not safe(path, folder)
        or checksum(path) != trained.get('adapter_sha256')
    ):
        raise ValueError('适配器未通过回读或摘要校验。')
    return path
