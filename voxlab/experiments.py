"""Paired native VoxCPM2 inference with a shared prompt cache and immutable outputs."""
import csv
import hashlib
import io
import random
import statistics
import time
import wave
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

from scripts.voxcpm2.model_artifacts import REVISION
from .contracts import native_revision, version, write_json, read_json, signature, digest
from .limits import PCM_LIMIT, validate_native_context, validate_native_segments
from .paths import MODEL, ROOT
from .voice.protocol import _tts_sentence_chunks, _voxcpm2_speech_input
from .voice.reference import Reference


class Variant(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, allow_inf_nan=False)
    name: str = Field(pattern=r'^[A-Za-z0-9][A-Za-z0-9_-]{0,39}$')
    cfg: float = Field(default=2.0, gt=0, le=10)
    steps: int = Field(default=10, ge=2, le=100)
    mode: Literal['continuation', 'reference', 'ref_continuation'] = 'continuation'


class Plan(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    repeat: int = Field(default=1, ge=1, le=100)
    prompts: list[str] = Field(min_length=1)
    variants: list[Variant] = Field(min_length=1)

    @field_validator('prompts')
    @classmethod
    def clean_prompts(cls, values):
        if any(not 1 <= len(t.strip()) <= 20000 for t in values):
            raise ValueError('每条合成文本需有 1 到 20000 个字符。')
        return [t.strip() for t in values]

    @field_validator('variants')
    @classmethod
    def unique_names(cls, variants):
        if len({v.name.lower() for v in variants}) != len(variants):
            raise ValueError('实验名称不能重复。')
        return variants


def seed_all(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def prompt_cache(model, reference, mode):
    kwargs = {}
    if mode in ('continuation', 'ref_continuation'):
        kwargs.update(prompt_text=reference.text, prompt_wav_path=io.BytesIO(reference.wav))
    if mode in ('reference', 'ref_continuation'):
        kwargs.update(reference_wav_path=io.BytesIO(reference.wav))
    return model.build_prompt_cache(**kwargs)


def prepare_segments(text):
    chunks, tail = _tts_sentence_chunks(text, max_chars=80, complete=True)
    if tail or not chunks:
        raise ValueError('无法完整分段。')
    return [' '.join(_voxcpm2_speech_input(part).split()) for part in chunks]


def render(model, cache, segments, variant):
    validate_native_segments(segments)
    pieces = []
    frames = 0
    reached_limit = False
    for text in segments:
        tokens = len(model.text_tokenizer(text))
        if not tokens:
            raise ValueError('分段缺少可读内容。')
        limit = min(1024, int(tokens * 6 + 10))
        signal, _, latent = model.generate_with_prompt_cache(
            target_text=text, prompt_cache=cache, cfg_value=variant.cfg, inference_timesteps=variant.steps,
            retry_badcase=False, max_len=limit)
        reached_limit |= latent.shape[0] >= limit
        audio = signal.squeeze(0).float().cpu().numpy()
        frames += audio.size
        if audio.ndim != 1 or not audio.size or not np.isfinite(audio).all() or frames * 2 > PCM_LIMIT:
            raise RuntimeError('音频无效或超过单条 20 MiB。请缩短输入。')
        pieces.append(audio)
    return np.concatenate(pieces), reached_limit


def save_wav(path, audio):
    if not audio.size or not np.isfinite(audio).all():
        raise RuntimeError('模型输出为空或包含非有限值。')
    peak = float(np.abs(audio).max())
    rms = float(np.sqrt(np.mean(audio.astype(np.float64)**2)))
    if rms < 1e-5:
        raise RuntimeError('生成了静音，未保存。')
    with wave.open(str(path), 'wb') as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(48000)
        wav.writeframes(np.rint(np.clip(audio, -1, 1) * 32767).astype('<i2').tobytes())
    return {'wav': path.name, 'seconds': round(audio.size / 48000, 5), 'peak': round(peak, 5),
            'rms': round(rms, 5), 'clipped_fraction': round(float(np.mean(np.abs(audio) > 1)), 7),
            'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def source_digest():
    digest = hashlib.sha256()
    vendor = ROOT / 'vendor/VoxCPM'
    for file in sorted(vendor.rglob('*.py')):
        digest.update(str(file.relative_to(vendor)).encode() + b'\0' + file.read_bytes())
    return digest.hexdigest()


def experiment_key(report):
    # Native synthesis does not depend on the streaming deployment or web UI.
    return signature({k:v for k,v in report.items() if k not in ('deployment_sha256','app_sha256')})


def verified_row(ticket, wav, key):
    try:
        if ticket.is_symlink() or wav.is_symlink() or not wav.is_file():
            raise ValueError
        item = read_json(ticket)
        row = item['row']
        if (item['key'] != signature([key,row]) or row['wav'] != wav.name
                or wav.stat().st_size > PCM_LIMIT+256 or digest(wav.read_bytes()) != row['sha256']):
            raise ValueError
        return row
    except (OSError,KeyError,TypeError,ValueError):
        raise ValueError('已完成样音或对应记录损坏，请恢复原文件或新建实验。') from None


def run(plan: Plan, reference: Reference, out: Path, *, compare=False, adapter=None,
        resume=False, pause_after=None, requested=None):
    segments = [prepare_segments(t) for t in plan.prompts]
    modes = sorted({v.mode for v in plan.variants})
    for parts in segments:
        validate_native_segments(parts)
        for mode in modes:
            validate_native_context(reference, mode, parts)
    import torch
    from voxcpm.model.voxcpm2 import VoxCPM2Model
    from .lora import adapter_config, load_adapter

    adapter_hash = digest(adapter.read_bytes()) if adapter else None
    report = {**version(), 'backend': 'native', 'model_revision': REVISION, 'source_sha256': source_digest(),
              'native_sha256': native_revision(),
              'gpu': torch.cuda.get_device_name(), 'torch': str(torch.__version__), 'lora_sha256': adapter_hash,
              'reference_sha256': reference.digest(), 'reference_seconds': reference.seconds,
              'reference_text_sha256': digest(reference.text.encode()),
              'prompts_sha256': [digest(t.encode()) for t in plan.prompts],
              'variants': [v.model_dump() for v in plan.variants],
              'repeat': plan.repeat, 'seed': plan.seed, 'sample_rate': 48000,
              'timing': 'render only, after prompt encoding, CUDA synchronized',
              'warmup': compare, 'human_listening': 'NOT_RUN'}
    report['requested'] = requested or plan.model_dump(exclude={'prompts'})
    report['effective'] = {**plan.model_dump(exclude={'prompts'}), 'lora_sha256': adapter_hash}
    job_hash = experiment_key(report)
    jobs = [(v, use) for v in plan.variants for use in ([False, True] if compare and adapter else [bool(adapter)])]
    total = len(jobs) * len(segments) * plan.repeat
    if pause_after is not None and not 0 < pause_after < total:
        raise ValueError('暂停位置必须小于总样本数。')
    record = out/'experiment.json'
    if resume:
        if not record.exists() or record.is_symlink() or experiment_key(read_json(record)) != job_hash:
            raise ValueError('输入、适配器、版本或实验设置已改变，不能在原目录恢复。')
    elif record.exists():
        raise ValueError('实验目录已存在。')
    else:
        write_json(record,report)
    report['measurements'] = []
    journal = out/'rows'
    if journal.is_symlink():
        raise ValueError('实验记录目录不能是链接。')
    journal.mkdir(exist_ok=True)
    verified = {}
    if resume:
        for ticket in journal.glob('*.wav.json'):
            verified[ticket.stem] = verified_row(ticket,out/ticket.stem,job_hash)
        if len(verified)==total and (out/'report.json').is_file():
            previous = read_json(out/'report.json')
            completed = previous.get('measurements',[])
            if (len(completed)==total and {r['wav']:r for r in completed}==verified
                    and all(previous.get(k)==v for k,v in report.items()
                            if k not in ('app_sha256','deployment_sha256','measurements'))):
                print('全部样音已核验，跳过模型加载和生成。')
                return previous
    seed_all(plan.seed)
    config = adapter_config(adapter) if adapter else None
    model = VoxCPM2Model.from_local(str(MODEL), optimize=False, device='cuda', lora_config=config)
    if model.sample_rate != 48000:
        raise RuntimeError('模型输出采样率不匹配。')
    if adapter and load_adapter(model, adapter) != adapter_hash:
        raise ValueError('适配器在加载过程中已改变。')
    caches = {mode: prompt_cache(model, reference, mode) for mode in modes}
    skipped = 0
    if compare:
        seed_all(plan.seed)
        render(model, caches[plan.variants[0].mode], ['今天的天气很好。'], plan.variants[0])
    for repeat in range(plan.repeat):
        for i, parts in enumerate(segments):
            seed = plan.seed + i + repeat * len(segments)
            for v, use in jobs if (repeat + i) % 2 == 0 else reversed(jobs):
                name = v.name + ('-lora' if use else '-base') if adapter else v.name
                filename = f'p{i+1:02d}-r{repeat+1:02d}-{name}.wav' if compare else 'speech.wav'
                ticket = journal/(filename+'.json')
                wav = out/filename
                if filename in verified:
                    report['measurements'].append(verified[filename])
                    skipped += 1
                    continue
                if adapter:
                    model.set_lora_enabled(use)
                seed_all(seed)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                audio, limited = render(model, caches[v.mode], parts, v)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                partial = wav.with_suffix('.partial')
                if partial.is_symlink():
                    raise ValueError('样音临时文件不能是链接。')
                stats = save_wav(partial, audio)
                partial.replace(wav)
                stats['wav'] = filename
                row = {'variant': name, 'prompt': i+1, 'repeat': repeat+1, 'seed': seed,
                       'segments': len(parts), 'cfg': v.cfg, 'steps': v.steps, 'mode': v.mode,
                       'lora': use, 'limit_reached': limited, 'elapsed_ms': round(1000*elapsed, 2),
                       'rtf': round(elapsed * 48000 / audio.size, 4),
                       'peak_allocated_mib': round(torch.cuda.max_memory_allocated() / 2**20), **stats}
                write_json(ticket, {'key': signature([job_hash,row]), 'row': row})
                report['measurements'].append(row)
                print(f"{filename}    {stats['seconds']:.2f} s    RTF {row['rtf']:.3f}" +
                      ('    已到长度上限，请检查尾音' if limited else ''))
                if len(report['measurements']) == pause_after:
                    print('已保存逐条结果，实验暂停。')
                    return None
    rows = report['measurements']
    report['median_rtf'] = {name: statistics.median(row['rtf'] for row in rows if row['variant'] == name)
                            for name in sorted({row['variant'] for row in rows})}
    with (out/'metrics.csv').open('w', encoding='utf-8-sig', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    report['reused_measurements'] = skipped
    write_json(out/'report.json',report)
    return report
