"""Size checks using the pinned tokenizer and audio geometry, without loading Torch."""
from functools import cache
import hashlib
import json
from math import prod
import re

from scripts.voxcpm2.model_artifacts import approved_files
from .errors import AppError
from .paths import ROOT, MODEL

from .contracts import PCM_LIMIT, streaming
# Native _inference breaks only when i > min_len (default 2), i starts at zero.
MIN_NATIVE_PATCHES = 4
_CJK = re.compile(r'[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0002a6df'
                  r'\U0002a700-\U0002b73f\U0002b740-\U0002b81f\U0002f800-\U0002fa1f]{2,}')
_HAN = re.compile(r'[\u4e00-\u9fff]{2,}')


def _read_verified(name):
    path = MODEL / name
    data = path.read_bytes()
    if path.is_symlink() or hashlib.sha256(data).hexdigest() != approved_files(ROOT)[name]['sha256']:
        raise RuntimeError('MODEL_CHECKSUM_MISMATCH: ' + name)
    return data


@cache
def geometry():
    cfg = json.loads(_read_verified('config.json'))
    vae = cfg['audio_vae_config']
    return (cfg['max_length'], vae['sample_rate'], cfg['patch_size'] * prod(vae['encoder_rates']),
            cfg['patch_size'] * prod(vae['decoder_rates']))


@cache
def _tokenizer():
    from tokenizers import Tokenizer
    tok = Tokenizer.from_str(_read_verified('tokenizer.json').decode())
    # Only cache the public vocabulary. Never retain user text or audio in a global cache.
    return tok


def token_count(text, *, streaming):
    tok = _tokenizer()
    # vLLM-Omni encodes each span separately and strips the initial BOS.
    tokens = tok.encode(text, add_special_tokens=False).tokens
    count = len(tokens)
    for token in tokens:
        clean = token.replace('▁', '')
        if streaming:
            # VoxCPM2Tokenizer + build_cjk_split_map in the pinned talker.
            split = _CJK.fullmatch(clean) and all(tok.token_to_id(c) is not None for c in clean)
        else:
            # mask_multichar_chinese_tokens in vendor/VoxCPM.
            split = _HAN.fullmatch(clean) and tok.token_to_id(clean) is not None
        if split:
            count += len(clean) - 1
    return count


def audio_positions(seconds):
    _, rate, patch_samples, _ = geometry()
    samples = round(seconds * 24000)
    divisor = patch_samples * 24000
    return (samples * rate + divisor - 1) // divisor


@cache
def stream_capacity():
    return streaming()['context']


def validate_stream(ref, segments, max_new_tokens):
    # Continuation prompt = reference audio + transcript + target + audio_start.
    fixed = audio_positions(ref.seconds) + token_count(ref.text, streaming=True) + 1
    remaining = stream_capacity() - fixed - max_new_tokens
    if remaining < 1 or any(token_count(text, streaming=True) > remaining for text in segments):
        raise AppError('TTS_CONTEXT_LIMIT', '参考录音、原文及合成文字超出流式上下文预算，请缩短后重试。', 422)


def validate_native_segments(segments):
    # Each patch is decoded as 16-bit mono. Reject impossible jobs before render.
    if len(segments) * MIN_NATIVE_PATCHES * geometry()[3] * 2 > PCM_LIMIT:
        raise ValueError('分段过多，最短输出也会超过单条 20 MiB，请拆分输入。')


def validate_native_context(ref, mode, segments):
    audio = audio_positions(ref.seconds)
    fixed = 1  # audio_start
    if mode != 'continuation':
        fixed += audio + 2  # ref_start, ref_end
    prefix = ''
    if mode != 'reference':
        fixed += audio
        prefix = ref.text
    for text in segments:
        limit = min(1024, token_count(text, streaming=False) * 6 + 10)
        if fixed + token_count(prefix + text, streaming=False) + limit > geometry()[0]:
            raise ValueError('参考和目标文字超出原生模型上下文预算，请缩短后重试。')
