"""Paired streaming benchmarks over a real loopback HTTP connection."""

import asyncio
from dataclasses import replace
from pathlib import Path
import secrets
import socket
import statistics
import time

import httpx
import numpy as np
import uvicorn

from .contracts import digest, stream_contract, write_json
from .experiments import Plan
from .gateway import create_app
from .smoke import Server, wav_bytes
from .voice.reference import Reference

ACTIVE_THRESHOLD = 130


def arrival_metrics(signal, arrivals):
    """Use complete signed PCM16 samples even across split transport blocks."""
    def reached(samples):
        return next((ms for size, ms in arrivals if size >= samples * 2), None)

    # Count both polarities including -32768 without int16 overflow.
    above = (signal >= ACTIVE_THRESHOLD) | (signal <= -ACTIVE_THRESHOLD)
    index = int(above.argmax()) if above.any() else None
    return {
        'first_audio_ms': arrivals[0][1],
        'first_bytes': arrivals[0][0],
        'first_480_ms': reached(23040),
        'first_active_ms': reached(index + 1) if index is not None else None,
        'active_offset_ms': round(index / 48, 3) if index is not None else None,
    }


def summarize(samples):
    results = {}
    for group in ('post', 'auto'):
        rows = [r for r in samples if r['variant'] == group]
        metrics = {}
        for key in ('rtf', 'first_audio_ms', 'elapsed_ms', 'queue_ms', 'chars_per_second',
                    'first_bytes', 'first_480_ms', 'first_active_ms', 'active_offset_ms'):
            values = [r[key] for r in rows if r[key] is not None]
            metrics[key] = statistics.median(values) if values else None
            if key in ('first_audio_ms', 'first_active_ms', 'first_480_ms'):
                metrics[key + '_p95'] = round(float(np.percentile(values, 95)), 3) if values else None
                metrics[key + '_count'] = len(values)
        results[group] = metrics
    return results


async def sample_memory(samples):
    try:
        while True:
            proc = await asyncio.create_subprocess_exec(
                'nvidia-smi',
                '--query-gpu=memory.used',
                '--format=csv,noheader,nounits',
                '--id=0',
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
            data, _ = await proc.communicate()
            if proc.returncode:
                return
            samples.append(int(data.strip()))
            await asyncio.sleep(0.35)
    except (OSError, ValueError):
        return


async def benchmark(out: Path, path: Path, repeat: int, timing):
    if not 1 <= repeat <= 50:
        raise ValueError('重复次数需在 1 到 50 之间。')
    plan = Plan.model_validate_json(path.read_bytes())
    if len(plan.variants) != 1 or plan.repeat != 1:
        raise ValueError('基准只接受一组参数，配置中 repeat 必须为 1。请用 --repeat 指定轮次。')
    contract = stream_contract({**plan.variants[0].model_dump(exclude={'name'}), 'seed': plan.seed})
    token = secrets.token_hex(32)
    app = create_app(token)
    service = app.state.voices
    baseline = service.config
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP)
    listener.bind(('127.0.0.1', 0))
    listener.listen()
    host = f'http://127.0.0.1:{listener.getsockname()[1]}'
    server = Server(uvicorn.Config(app, access_log=False, log_level='critical', log_config=None))
    serving = asyncio.create_task(server.serve(sockets=[listener]))
    memory, rows = [], []
    ref = Reference.default()
    report = {
        **contract,
        'startup': timing,
        'repeat': repeat,
        'measurements': rows,
        'reference_sha256': ref.digest(),
        'reference_text_sha256': digest(ref.text.encode()),
        'seed_scope': 'engine initialization only, not reset per request',
        'stream_limit_observable': False,
        'clipping_measure': 'PCM16 full scale samples',
        'reference': 'synthetic',
        'prompts_sha256': [digest(t.encode()) for t in plan.prompts],
        'timing': 'loopback HTTP, after engine ready, includes queue',
        'first_active_threshold_pcm16': ACTIVE_THRESHOLD,
        'first_480_ms_definition': 'receipt of 23040 complete PCM16 samples at 48 kHz',
        'human_listening': 'NOT_RUN',
    }
    sampler = asyncio.create_task(sample_memory(memory))
    try:
        while not server.started:
            if serving.done():
                await serving
                raise RuntimeError('基准网关启动失败。')
            await asyncio.sleep(0.05)
        async with httpx.AsyncClient(
            base_url=host, headers={'Authorization': 'Bearer ' + token}, timeout=150, trust_env=False
        ) as client:

            async def measure(prompt, number, trial, variant):
                service.config = replace(baseline, http_reuse_from=0 if variant == 'post' else 3)
                start = time.monotonic()
                pcm = bytearray()
                arrivals = []
                async with client.stream('POST', '/v1/voice/tts/stream', json={'text': prompt}) as response:
                    response.raise_for_status()
                    async for chunk in response.aiter_bytes():
                        if chunk:
                            arrivals.append((len(pcm) + len(chunk), round(1000 * (time.monotonic() - start), 3)))
                            pcm.extend(chunk)
                end = time.monotonic()
                if not pcm or len(pcm) % 2 or not any(pcm):
                    raise RuntimeError('基准返回无效音频。')
                header = response.headers
                audio = wav_bytes(bytes(pcm))
                seconds = len(pcm) / 96000
                name = f'p{number:02}-r{trial:02}-{variant}.wav'
                (out / name).write_bytes(audio)
                signal = np.frombuffer(pcm, dtype='<i2')
                return dict(
                    variant=variant,
                    prompt=number,
                    repeat=trial,
                    wav=name,
                    sha256=digest(audio),
                    limit_reached=None,
                    clipped_fraction=float(np.mean((signal == -32768) | (signal == 32767))),
                    transport=header['x-tts-transport'],
                    segments=int(header['x-tts-segments']),
                    queue_ms=float(header['x-tts-queue-ms']),
                    **arrival_metrics(signal, arrivals),
                    elapsed_ms=round((end - start) * 1000, 3),
                    seconds=round(seconds, 5),
                    chars_per_second=round(len(prompt) / (end - start), 3),
                    rtf=round((end - start) / seconds, 5),
                )

            report['warmup'] = await measure('你好，今天的天气真好。', 0, 0, 'warmup')
            for trial in range(1, repeat + 1):
                for i, prompt in enumerate(plan.prompts, 1):
                    for mode in ['post', 'auto'] if (trial + i) % 2 == 0 else ['auto', 'post']:
                        row = await measure(prompt, i, trial, mode)
                        rows.append(row)
                        print(row['wav'], row['transport'], row['first_audio_ms'], flush=True)
                        write_json(out / 'progress.json', report)

        report['summary'] = summarize(rows)
        report['by_segment_count'] = {
            str(n): summarize([r for r in rows if r['segments'] == n])
            for n in sorted({r['segments'] for r in rows})
        }
        report['peak_device_used_mib'] = max(memory, default=None)
        report['gpu_samples'] = len(memory)
        report['paired_wav_equal'] = [
            rows[i]['sha256'] == rows[i + 1]['sha256'] for i in range(0, len(rows), 2)
        ]
        report['status'] = 'PASS'
        write_json(out / 'report.json', report)
    finally:
        sampler.cancel()
        await asyncio.gather(sampler, return_exceptions=True)
        server.should_exit = True
        await serving
        listener.close()
    return plan
