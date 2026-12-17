"""Verified two-generation training checkpoints. No transcripts or PCM are stored."""

import hashlib
import os
import random
import re

import numpy as np

from .contracts import signature, atomic_bytes


def dataset_digest(rows):
    return signature(
        [(row.line, row.digest.hex(), hashlib.sha256(row.text.encode()).hexdigest()) for row in rows]
    )


def get_rng(shuffle):
    import torch

    algo, values, offset, gaussian, cached = np.random.get_state()
    return {
        'shuffle': shuffle.getstate(),
        'python': random.getstate(),
        'numpy': (algo, values.tolist(), offset, gaussian, cached),
        'torch': torch.get_rng_state(),
        'cuda': torch.cuda.get_rng_state_all(),
    }


def set_rng(state, shuffle):
    import torch

    shuffle.setstate(state['shuffle'])
    random.setstate(state['python'])
    algo, values, offset, gaussian, cached = state['numpy']
    np.random.set_state((algo, np.array(values, dtype=np.uint32), offset, gaussian, cached))
    torch.set_rng_state(state['torch'])
    torch.cuda.set_rng_state_all(state['cuda'])


def candidates(out):
    return sorted(
        (p for p in out.glob('step-*.pt') if re.fullmatch(r'step-\d{12}\.pt', p.name)), reverse=True
    )


def checksum(file):
    with file.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _load(path):
    import torch

    return torch.load(path, map_location='cpu', weights_only=True)


def last(out, expected):
    for path in candidates(out):
        try:
            if path.is_symlink() or checksum(path) != path.with_suffix('.sha256').read_text():
                continue
            data = _load(path)
        except (OSError, ValueError, RuntimeError, EOFError):
            continue
        if data.get('recipe') != expected:
            raise ValueError('检查点与语料、模型版本、应用代码或训练参数不一致。')
        if data['step'] == int(path.stem[5:]):
            return data
    raise ValueError('未找到完整且摘要匹配的训练检查点。')


def save(out, state):
    import torch

    step = state['step']
    path = out / f'step-{step:012}.pt'
    tmp = path.with_suffix('.partial')
    try:
        with tmp.open('wb') as stream:
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
        check = _load(tmp)
        if (
            check['step'] != step
            or check['recipe'] != state['recipe']
            or any(not torch.equal(t, check['weights'][name]) for name, t in state['weights'].items())
        ):
            raise RuntimeError('训练检查点回读失败。')
        sha = checksum(tmp)
        tmp.replace(path)
        atomic_bytes(path.with_suffix('.sha256'), sha.encode())
        # Prune only after publishing, keeping the newest valid predecessor.
        previous = False
        for old in candidates(out):
            if old >= path:
                continue
            sidecar = old.with_suffix('.sha256')
            if not previous and sidecar.exists() and checksum(old) == sidecar.read_text():
                previous = True
                continue
            old.unlink(missing_ok=True)
            sidecar.unlink(missing_ok=True)
    finally:
        tmp.unlink(missing_ok=True)


def restore(state, model, optimizer, shuffle):
    import torch

    params = {name: t for name, t in model.named_parameters() if t.requires_grad}
    if params.keys() != state['weights'].keys():
        raise ValueError('检查点参数名不匹配。')
    with torch.no_grad():
        for name, tensor in params.items():
            old = state['weights'][name]
            if old.shape != tensor.shape or not torch.isfinite(old).all():
                raise ValueError('检查点权重无效。')
            tensor.copy_(old)
    optimizer.load_state_dict(state['optimizer'])
    set_rng(state['rng'], shuffle)
