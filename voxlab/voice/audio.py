"""Bounded in-memory reference decoding; no Torch, external paths or network input."""
import io
import struct
import time
import wave

from ..errors import AppError

MAX_REFERENCE_BYTES = 20 * 1024 * 1024
REFERENCE_SAMPLE_RATE = 24000


def _check_wav_chunks(data: bytes) -> None:
    """FFmpeg can return successful partial PCM at EOF. Check known RIFF sizes first."""
    if data[:4] not in (b'RIFF', b'RIFX', b'RF64') or data[8:12] != b'WAVE':
        return
    endian = '>' if data[:4] == b'RIFX' else '<'
    size = struct.unpack_from(endian+'I', data, 4)[0]
    # Encoders writing into a pipe may use an unknown-size sentinel.
    end = len(data) if size in (0, 0xffffffff) else size + 8
    error = AppError('VOICE_WAV_INCOMPLETE', 'WAV 数据块不完整，请重新导出录音。', 422)
    if end > len(data) or end < 12:
        raise error
    pos, align, rf64_data = 12, 0, None
    while pos < end:
        if pos + 8 > end:
            raise error
        kind, count = struct.unpack_from(endian+'4sI', data, pos)
        pos += 8
        if kind == b'data' and count == 0xffffffff:
            count = rf64_data if rf64_data is not None else end - pos
        if pos + count > end:
            raise error
        if kind == b'ds64' and count >= 16:
            rf64_data = struct.unpack_from('<Q', data, pos + 8)[0]
        if kind == b'fmt ' and count >= 16:
            fmt = struct.unpack_from(endian+'H', data, pos)[0]
            if fmt in (1, 3, 0xfffe):
                align = struct.unpack_from(endian+'H', data, pos+12)[0]
        if kind == b'data' and align and count % align:
            raise error
        pos += count + (count & 1)


def normalize_reference(data: bytes):
    if not data:
        raise AppError('VOICE_AUDIO_EMPTY', '参考录音不能为空。', 422)
    if len(data) > MAX_REFERENCE_BYTES:
        raise AppError('VOICE_AUDIO_TOO_LARGE', '参考录音超过 20 MiB。', 413)
    _check_wav_chunks(data)
    try:
        import av
        import numpy as np
    except ImportError:
        raise AppError('TTS_DEPENDENCIES_MISSING', '请安装 TTS 音频依赖。', 503) from None
    try:
        chunks, samples = [], 0
        deadline = time.monotonic() + 15
        with av.open(io.BytesIO(data), mode='r', options={'protocol_whitelist': 'pipe'}) as container:
            if not set(container.format.name.split(',')) & {'wav', 'flac', 'mp3', 'mov', 'mp4', 'm4a', 'matroska', 'webm', 'ogg'}:
                raise ValueError('container')
            stream = next((s for s in container.streams if s.type == 'audio'), None)
            if stream is None or not 8000 <= int(stream.sample_rate or 0) <= 192000 or not 1 <= stream.channels <= 8:
                raise ValueError('geometry')
            rate = stream.sample_rate
            # The last AAC access unit may extend past the MP4 edit list. Allow
            # at most one partial frame, and only trim a declared, verified tail.
            duration_samples = None
            if ('mov' in container.format.name.split(',') and stream.codec_context.name == 'aac'
                    and stream.duration and stream.time_base):
                duration_samples = round(stream.duration * stream.time_base * rate)
            frame_size = 0
            resampler = av.AudioResampler(format='fltp', layout='mono', rate=REFERENCE_SAMPLE_RATE)
            for frame in container.decode(stream):
                samples += frame.samples
                frame_size = min(2048, frame.samples) if duration_samples is not None else 0
                if (frame.sample_rate != rate or samples > rate * 30 + max(0, frame_size - 1)
                        or time.monotonic() > deadline):
                    raise AppError('VOICE_AUDIO_LIMIT', '参考录音超过 30 秒或解码超时。', 422)
                chunks.extend(f.to_ndarray().reshape(-1) for f in resampler.resample(frame))
            chunks.extend(f.to_ndarray().reshape(-1) for f in resampler.resample(None))
        if not chunks:
            raise ValueError('empty')
        pcm = np.concatenate(chunks).astype(np.float32)
        if duration_samples is not None and 0 < samples - duration_samples < frame_size:
            samples = duration_samples
            pcm = pcm[:round(samples * REFERENCE_SAMPLE_RATE / rate)]
        if samples > rate * 30:
            raise AppError('VOICE_AUDIO_LIMIT', '参考录音超过 30 秒或解码超时。', 422)
        if samples < 2 * rate:
            raise AppError('VOICE_AUDIO_DURATION', '参考录音须为 2–30 秒。', 422)
        if not np.isfinite(pcm).all():
            raise ValueError('nonfinite')
        pcm -= float(pcm.mean())
        duration = pcm.size / REFERENCE_SAMPLE_RATE
        if not 2 <= duration <= 30:
            raise AppError('VOICE_AUDIO_DURATION', '参考录音须为 2–30 秒。', 422)
        if float(np.sqrt(np.mean(pcm ** 2))) < 0.01:
            raise AppError('VOICE_AUDIO_QUIET', '参考录音过于安静或为空白录音。', 422)
        peak = float(np.max(np.abs(pcm)))
        if peak > 0.85:
            pcm *= 0.85 / peak
        output = io.BytesIO()
        with wave.open(output, 'wb') as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(REFERENCE_SAMPLE_RATE)
            wav.writeframes((pcm * 32767).astype('<i2').tobytes())
        return output.getvalue(), duration
    except AppError:
        raise
    except Exception:
        raise AppError('VOICE_AUDIO_INVALID', '无法解码参考录音，请使用 WAV、FLAC、M4A、MP3、WebM 或 OGG。', 415) from None
