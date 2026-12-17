"""The shared Yundou speaker is one project-generated bilingual recording."""
from functools import cache
import hashlib
from importlib.resources import files

from ..errors import AppError

REFERENCE_TEXT = "今天我们一起看看窗外的蓝天。What a lovely day!"
REFERENCE_SHA256 = "6930e07182ed6a9410fcfa2add3089ba227d0ed35c074dccfd6eaf67e8fdae2b"


@cache
def reference_audio() -> bytes:
    asset = files(__package__).joinpath("assets", "yundou-neutral-v1.wav")
    try:
        wav = asset.read_bytes()
    except OSError:
        raise AppError("VOICE_REFERENCE_UNAVAILABLE", "云兜默认音色的参考录音不可用。", 503) from None
    if hashlib.sha256(wav).hexdigest() != REFERENCE_SHA256:
        raise AppError("VOICE_REFERENCE_UNAVAILABLE", "云兜默认音色的参考录音校验失败。", 503)
    return wav
