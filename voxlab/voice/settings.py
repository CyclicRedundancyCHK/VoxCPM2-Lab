"""Fixed model and format, bounded time and memory for the adapter."""
from dataclasses import dataclass, field
from ..paths import UPSTREAM

MODEL_ID = 'openbmb/VoxCPM2'


@dataclass(frozen=True)
class TTSSettings:
    voxcpm_base_url: str = UPSTREAM
    voxcpm_api_key: str = field(default='', repr=False)
    voxcpm_ws_path: str = '/v1/audio/speech/stream'
    sample_rate: int = 48000
    timeout_seconds: float = 120
    queue_timeout_seconds: float = 5
    tts_chunk_chars: int = 80
    http_reuse_from: int = 3
    max_audio_bytes: int = 20 * 1024 * 1024
    max_text_chars: int = 20000
    max_new_tokens: int = 1024
    managed_auth: bool = False
