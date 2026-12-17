"""Local single-user adapter. References live only for the current gateway session."""
import asyncio
import secrets
import time
from uuid import uuid4

import httpx

from ..errors import AppError
from ..contracts import stream_contract, streaming
from ..limits import geometry, validate_stream
from ..paths import UPSTREAM, local_secret
from .reference import Reference
from .settings import MODEL_ID, TTSSettings


class VoiceService:
    def __init__(self, token, http=None, *, reuse=True):
        if not token:
            raise ValueError('Missing gateway credential')
        self._authorization = ('Bearer ' + token).encode('ascii')
        self._actor = object()
        self.sessions = set()
        self.profiles = {}
        self.warmup_ms = None
        self.config = TTSSettings(managed_auth=True, http_reuse_from=streaming()['http_reuse_from'] if reuse else 0)
        self.slots = asyncio.Semaphore(streaming()['slots'])
        self.uploads = asyncio.Semaphore(2)
        self.http = http or httpx.AsyncClient(timeout=120, trust_env=False)

    async def warmup(self):
        """Run one complete default-voice request before opening the gateway."""
        from .http_stream import HTTPAudio

        self.warmup_ms = None
        start = time.monotonic()
        audio = HTTPAudio(self, self._actor, '春天到了，我们去河边散步吧。')
        try:
            await audio.prepare()
            nonzero = False
            async for block in audio.chunks():
                nonzero = nonzero or any(block)
            if not nonzero:
                raise RuntimeError('流式预热未获得有效音频。')
        finally:
            await audio.close()
        self.warmup_ms = round(1000 * (time.monotonic() - start), 3)

    async def close(self):
        for session in tuple(self.sessions):
            await session.revoke('service_shutdown')
        self.profiles.clear()
        await self.http.aclose()

    def authenticate(self, headers):
        if not secrets.compare_digest(headers.get('authorization', '').encode(), self._authorization):
            raise AppError('UNAUTHORIZED', '需要本项目的访问凭据。', 401)
        return self._actor

    def check(self, actor, profile_id=None):
        if actor is not self._actor:
            raise AppError('UNAUTHORIZED', '访问凭据无效。', 401)
        if profile_id and profile_id not in self.profiles:
            raise AppError('VOICE_PROFILE_NOT_FOUND', '音色不存在或已删除。', 404)

    async def register(self, actor, name, text, consent, audio):
        self.check(actor)
        if not isinstance(name, str) or not 1 <= len(name.strip()) <= 120:
            raise AppError('VOICE_PROFILE_INVALID', '音色名称需为 1 至 120 字。', 422)
        reference = await asyncio.to_thread(Reference.from_audio, audio, text, consent)
        await asyncio.to_thread(validate_stream, reference, (), self.config.max_new_tokens)
        # No await between the quota check and publish.
        if len(self.profiles) >= 16 or sum(len(r.wav) for _, r in self.profiles.values()) + len(reference.wav) > 16 * 1024**2:
            raise AppError('VOICE_PROFILE_QUOTA', '本次会话的音色已达上限。', 429)
        profile_id = uuid4().hex
        info = {'id': profile_id, 'name': name.strip(), 'duration_seconds': reference.seconds, 'sample_rate': 24000}
        self.profiles[profile_id] = (info, reference)
        return {'profile': info}

    async def delete(self, actor, profile_id):
        self.check(actor, profile_id)
        del self.profiles[profile_id]
        for session in tuple(self.sessions):
            if session._profile_id == profile_id:
                await session.revoke('profile_deleted')
        return {'ok': True, 'profile_id': profile_id}

    def _reference(self, actor, profile_id):
        self.check(actor, profile_id)
        if not profile_id:
            return Reference.default()
        entry = self.profiles.get(profile_id)
        if not entry:
            raise AppError('VOICE_PROFILE_NOT_FOUND', '音色已删除。', 404)
        return entry[1]

    def voice(self, actor, profile_id=None):
        return self._reference(actor, profile_id).payload()

    async def validate_segments(self, actor, profile_id, segments, previous=0):
        reference = self._reference(actor, profile_id)
        # The streaming engine can stop earlier than the native model. A
        # nonempty segment still needs at least one decoded 16-bit patch.
        if (previous + len(segments)) * geometry()[3] * 2 > self.config.max_audio_bytes:
            raise AppError('TTS_OUTPUT_LIMIT', '分段过多，最短输出也会超过 20 MiB。', 422)
        await asyncio.to_thread(validate_stream, reference, segments, self.config.max_new_tokens)
        self.check(actor, profile_id)

    async def authenticated_upstream_key(self):
        if self.config.voxcpm_base_url != UPSTREAM:
            raise AppError('TTS_UNAVAILABLE', '推理地址不匹配。', 503)
        url = UPSTREAM + '/v1/models'
        challenge = await self.http.get(url, timeout=2, follow_redirects=False)
        if challenge.status_code != 401:
            raise AppError('TTS_UNAVAILABLE', '专用推理服务未启用身份验证。', 503)
        key = local_secret('inference')
        if key:
            accepted = await self.http.get(url, headers={'Authorization': 'Bearer ' + key},
                                           timeout=2, follow_redirects=False)
            if accepted.status_code == 200 and any(m.get('id') == MODEL_ID for m in accepted.json()['data']):
                return key
        raise AppError('TTS_UNAVAILABLE', '专用推理服务身份验证失败或模型不匹配。', 503)

    async def status(self):
        try:
            await self.authenticated_upstream_key()
            ready = True
        except (httpx.HTTPError, TimeoutError, AppError, KeyError, ValueError):
            ready = False
        contract = stream_contract()
        contract['effective']['http_reuse_from'] = self.config.http_reuse_from
        return {'model': MODEL_ID, 'upstream_reachable': ready, 'inference_verified': False,
                'warmup_ms': self.warmup_ms,
                'contract': contract,
                'channels': 1, 'sample_rate': 48000, 'encoding': 'pcm_s16le',
                'http_streaming': True, 'incremental_text': True, 'persistent_profiles': False}
