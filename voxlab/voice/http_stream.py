"""Owned, segmented HTTP synthesis with preflight and revocation-aware cleanup."""
import asyncio
import secrets

import httpx
from fastapi import HTTPException
from fastapi.responses import StreamingResponse

from ..errors import AppError
from .protocol import _bounded_cleanup, _bearer_header, _tts_sentence_chunks, _voxcpm2_speech_input
from . import omni
from .settings import MODEL_ID


def _is_pcm(content_type, rate):
    # The pinned service normally sends bare audio/pcm. Never relabel a
    # conflicting explicit format as the 48 kHz mono stream promised below.
    media, *params = content_type.lower().split(';')
    if media.strip() != 'audio/pcm':
        return False
    allowed = {'rate': str(rate), 'channels': '1'}
    for param in params:
        key, sep, value = param.partition('=')
        expected = allowed.pop(key.strip(), None)
        if not sep or expected is None or value.strip() not in (expected, f'"{expected}"'):
            return False
    return True


class HTTPAudio:
    def __init__(self, service, actor, text, profile_id=None):
        self.service, self.actor, self.profile_id = service, actor, profile_id
        self.config = service.config
        self.check()
        self.text = text
        self.response = None
        self.socket = self.active_chunk = None
        self.queue_ms = 0
        self.iterator = None
        self.slot_held = False
        self.total_bytes = 0
        self.deadline = None
        self.cleanup_task = None
        self.watcher = asyncio.create_task(self.watch_access())

    def check(self):
        self.service.check(self.actor, self.profile_id)

    async def watch_access(self):
        while True:
            await asyncio.sleep(0.1)
            self.check()

    async def wait(self, operation):
        task = asyncio.ensure_future(operation)
        try:
            async with asyncio.timeout_at(self.deadline):
                done, _ = await asyncio.wait({task, self.watcher}, return_when=asyncio.FIRST_COMPLETED)
                if self.watcher in done:
                    await self.watcher
                return await task
        except BaseException:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            raise

    async def prepare(self):
        parts, _ = _tts_sentence_chunks(self.text, max_chars=self.config.tts_chunk_chars, complete=True)
        self.segments = [_voxcpm2_speech_input(part) for part in parts]
        await self.service.validate_segments(self.actor, self.profile_id, self.segments)
        await self.wait(self.acquire())
        self.deadline = asyncio.get_running_loop().time() + self.config.timeout_seconds
        self.iterator = self.generate()
        try:
            self.first = await self.wait(anext(self.iterator))
            self.check()
        except StopAsyncIteration:
            raise HTTPException(502, 'TTS upstream returned no audio') from None

    async def acquire(self):
        start = asyncio.get_running_loop().time()
        await omni.acquire(self,self.service.slots,self.config.queue_timeout_seconds)
        self.queue_ms = round((asyncio.get_running_loop().time()-start)*1000,3)

    async def reuse_reference(self, key, voice):
        # A single authenticated upstream session belongs to this HTTP body only.
        rid = 'vox-' + secrets.token_hex(16)
        try:
            self.socket = await omni.connect(self.config,key,omni.websocket_connect)
            self.check()
            await omni.configure(self.socket, self.config, voice, rid, rid)
            for index, text in enumerate(self.segments):
                self.check()
                self.active_chunk = f'{rid}:{index}'
                async for pcm in omni.segment(self.socket, self.config, text, self.active_chunk, index):
                    self.check()
                    self.total_bytes += len(pcm)
                    if self.total_bytes > self.config.max_audio_bytes:
                        raise HTTPException(502,'TTS upstream exceeded the audio limit')
                    yield pcm
                    # A profile can be deleted while the HTTP writer is paused.
                    # Recheck before asking the upstream for even one more frame.
                    self.check()
                self.active_chunk = None
        except (AppError,HTTPException,TimeoutError):
            raise
        except Exception:
            raise HTTPException(502,'TTS upstream stream failed') from None

    async def generate(self):
        upstream_key = await self.service.authenticated_upstream_key()
        # Acquire a lease before reading, hashing and encoding a private WAV.
        # Perform the file work off the event loop so other streams can play.
        voice = await asyncio.to_thread(self.service.voice, self.actor, self.profile_id)
        if self.config.http_reuse_from and len(self.segments) >= self.config.http_reuse_from:
            async for pcm in self.reuse_reference(upstream_key,voice):
                yield pcm
            return
        for text in self.segments:
            self.check()
            payload = {**voice, 'input': text,
                       'stream': True, 'stream_format': 'audio', 'max_new_tokens': self.config.max_new_tokens}
            # wait() owns the deadline for this response. A separate transport
            # timeout can enter HTTPX cleanup just as wait() cancels its reader.
            outgoing = self.service.http.build_request('POST', self.config.voxcpm_base_url + '/v1/audio/speech',
                        headers=_bearer_header(upstream_key), json=payload, timeout=None)
            self.response = await self.service.http.send(outgoing, stream=True, follow_redirects=False)
            try:
                if self.response.status_code != 200:
                    raise HTTPException(502, 'TTS upstream rejected the request')
                if not _is_pcm(self.response.headers.get('content-type', ''), self.config.sample_rate):
                    raise HTTPException(502, 'TTS upstream returned an unexpected audio format')
                pending, received = b'', False
                async for raw in self.response.aiter_bytes():
                    self.total_bytes += len(raw)
                    if self.total_bytes > self.config.max_audio_bytes:
                        raise HTTPException(502, 'TTS upstream exceeded the audio limit')
                    pending += raw
                    length = len(pending) // 2 * 2
                    if length:
                        chunk, pending = pending[:length], pending[length:]
                        received = True
                        yield chunk
                if pending or not received:
                    raise HTTPException(502, 'TTS upstream returned invalid or empty PCM')
            finally:
                await _bounded_cleanup(self.response.aclose(), self.config.queue_timeout_seconds)
                self.response = None

    async def chunks(self):
        try:
            yield self.first
            while True:
                try:
                    chunk = await self.wait(anext(self.iterator))
                except StopAsyncIteration:
                    self.check()
                    return
                yield chunk
        except (httpx.HTTPError, TimeoutError, HTTPException, AppError):
            raise RuntimeError('TTS stream interrupted') from None
        finally:
            await self.close()

    async def close(self):
        if self.cleanup_task is None:
            self.cleanup_task = asyncio.create_task(self._close())
        await asyncio.shield(self.cleanup_task)

    async def _close(self):
        self.watcher.cancel()
        await asyncio.gather(self.watcher, return_exceptions=True)
        try:
            if self.iterator is not None:
                await _bounded_cleanup(self.iterator.aclose(), self.config.queue_timeout_seconds)
            if self.response is not None:
                await _bounded_cleanup(self.response.aclose(), self.config.queue_timeout_seconds)
            if self.socket is not None:
                await omni.close(self.socket,self.config.queue_timeout_seconds,self.active_chunk)
                self.socket = None
        finally:
            omni.release(self,self.service.slots)


class AudioResponse(StreamingResponse):
    def __init__(self, audio):
        self.audio = audio
        super().__init__(audio.chunks(), media_type='application/octet-stream', headers={
            'X-Audio-Format': 'pcm_s16le', 'X-Audio-Sample-Rate': '48000', 'X-Audio-Channels': '1',
            'X-TTS-Backend': 'voxcpm2', 'X-TTS-Model-ID': MODEL_ID,
            'X-TTS-Queue-MS': str(audio.queue_ms), 'X-TTS-Segments': str(len(audio.segments)),
            'X-TTS-Transport': 'session' if audio.socket is not None else 'http',
            'Cache-Control': 'no-store, no-transform', 'X-Accel-Buffering': 'no'})

    async def __call__(self, scope, receive, send):
        async def send_checked(message):
            if message.get('more_body'):
                # Check in the writer task, immediately before every PCM write.
                self.audio.check()
            await send(message)

        async def send_bounded(message):
            # A slow client can stall a write while chunks() is suspended at
            # yield. Keep the same deadline and revocation watch during writes.
            try:
                if message['type'] == 'http.response.start' or message.get('more_body'):
                    await self.audio.wait(send_checked(message))
                else:
                    # chunks() has already stopped the watcher before the EOF.
                    async with asyncio.timeout_at(self.audio.deadline):
                        await send(message)
            except (TimeoutError, AppError):
                raise RuntimeError('TTS stream interrupted') from None

        try:
            await super().__call__(scope, receive, send_bounded)
        finally:
            await self.audio.close()


async def wait_disconnect(request):
    while True:
        message = await request.receive()
        if message.get('type') == 'http.disconnect':
            return
        await asyncio.sleep(0)


async def stream_http(request, service, actor, text, profile_id):
    audio = HTTPAudio(service, actor, text, profile_id)
    prepare = asyncio.create_task(audio.prepare())
    disconnected = asyncio.create_task(wait_disconnect(request))
    try:
        done, _ = await asyncio.wait({prepare, disconnected}, return_when=asyncio.FIRST_COMPLETED)
        if disconnected in done:
            raise AppError('TTS_CLIENT_DISCONNECTED', '合成请求已断开。', 503)
        await prepare
    except BaseException as exc:
        prepare.cancel()
        await asyncio.gather(prepare, return_exceptions=True)
        await audio.close()
        if isinstance(exc, HTTPException):
            raise AppError('TTS_BUSY' if exc.status_code == 429 else 'TTS_UPSTREAM_ERROR', str(exc.detail), exc.status_code) from None
        if isinstance(exc, (httpx.HTTPError, TimeoutError)):
            raise AppError('TTS_UNAVAILABLE', '语音推理服务不可用或超时。', 503) from None
        raise
    finally:
        disconnected.cancel()
        await asyncio.gather(disconnected, return_exceptions=True)
    return AudioResponse(audio)
