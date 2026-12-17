"""Build an offline, relative-path audition sheet from the actual rendered WAVs."""
import hashlib
import json
from pathlib import Path
import wave

import numpy as np


def write_listening_page(out, report, prompts=None):
    tracks = []
    for item in report['measurements']:
        path = out / item['wav']
        if path.parent != out or hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
            raise ValueError('音频文件校验失败。')
        with wave.open(str(path)) as f:
            if f.getparams()[:3] != (1, 2, 48000):
                raise ValueError('音频格式不匹配。')
            x = np.frombuffer(f.readframes(f.getnframes()), '<i2').astype(np.float32)
        stride = max(1, int(np.ceil(x.size / 440)))
        peaks = np.maximum.reduceat(np.abs(x), np.arange(0, x.size, stride))
        tracks.append({**item, 'wave': np.rint(peaks / 327.68).astype(int).tolist()})
    if prompts and [hashlib.sha256(t.encode()).hexdigest() for t in prompts] != report['prompts_sha256']:
        raise ValueError('试听文字与样音不匹配。')
    payload = json.dumps({'tracks': tracks, 'prompts': prompts}, ensure_ascii=False, separators=(',', ':'))
    template = Path(__file__).with_name('listen.html').read_text(encoding='utf-8')
    (out/'试听对照.html').write_text(template.replace('/*DATA*/null', payload.replace('<', r'\u003c')),
                                     encoding='utf-8')
