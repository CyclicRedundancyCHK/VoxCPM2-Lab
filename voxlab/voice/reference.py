"""Shared conditioning input for native experiments and vLLM streaming."""
import base64
from dataclasses import dataclass, field
import hashlib

from ..errors import AppError
from . import default_voice
from .audio import normalize_reference
from .settings import MODEL_ID


@dataclass(frozen=True)
class Reference:
    wav: bytes = field(repr=False)
    text: str = field(repr=False)
    seconds: float

    @classmethod
    def default(cls):
        return cls(default_voice.reference_audio(), default_voice.REFERENCE_TEXT, 5.28)

    @classmethod
    def from_audio(cls, data, transcript, consent):
        if consent is not True:
            raise AppError('VOICE_CONSENT_REQUIRED', '使用参考音频前须确认已获本人知情同意。', 422)
        if not isinstance(transcript, str) or not 1 <= len(transcript.strip()) <= 4000:
            raise AppError('VOICE_REFERENCE_TEXT', '请提供 1 至 4000 字的录音原文。', 422)
        wav, seconds = normalize_reference(data)
        return cls(wav, transcript.strip(), seconds)

    def payload(self):
        return {'model': MODEL_ID, 'voice': 'default', 'response_format': 'pcm',
                'ref_audio': 'data:audio/wav;base64,' + base64.b64encode(self.wav).decode('ascii'),
                'ref_text': self.text}

    def digest(self):
        return hashlib.sha256(self.wav).hexdigest()
