"""Authenticated, loopback-only HTTP and WebSocket adapter for the streaming baseline."""
import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, WebSocket
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from python_multipart.exceptions import MultipartParseError
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser

from .errors import AppError
from .voice.audio import MAX_REFERENCE_BYTES
from .voice.http_stream import stream_http
from .voice.protocol import REALTIME_PROTOCOL_VERSION
from .voice.realtime import RealtimeSession
from .voice.service import VoiceService


class SpeechRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    text: str = Field(min_length=1, max_length=20000)
    profile_id: str | None = Field(default=None, min_length=1, max_length=128)


class ReferenceParser(MultiPartParser):
    # No upload spooling to disk. The input stream itself has a hard cap.
    spool_max_size = MAX_REFERENCE_BYTES + 256 * 1024
    complete = False

    def on_end(self):
        self.complete = True
        super().on_end()


async def bounded_stream(request, limit):
    async for data in request.stream():
        limit -= len(data)
        if limit < 0:
            raise AppError('TOO_LARGE', '请求过大。', 413)
        yield data


def create_app(token, *, reuse=True, warmup=False):
    service = VoiceService(token, reuse=reuse)

    @asynccontextmanager
    async def lifespan(app):
        try:
            if warmup:
                await service.warmup()
            yield
        finally:
            await service.close()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.voices = service

    @app.exception_handler(AppError)
    async def app_error(request, exc):
        return JSONResponse({'code': exc.code, 'message': exc.message}, status_code=exc.status,
                            headers={'Retry-After': '5'} if exc.status == 429 else {})

    @app.get('/v1/voice/status')
    async def status(request: Request):
        service.authenticate(request.headers)
        return await service.status()

    @app.get('/v1/voice/profiles')
    async def profiles(request: Request):
        service.authenticate(request.headers)
        return {'profiles': [info for info, _ in service.profiles.values()]}

    @app.post('/v1/voice/profiles', status_code=201)
    async def create(request: Request):
        actor = service.authenticate(request.headers)
        if request.headers.get('content-type', '').split(';')[0] != 'multipart/form-data':
            raise AppError('VOICE_MULTIPART_REQUIRED', '请使用 multipart/form-data 上传。', 422)
        if service.uploads.locked():
            raise AppError('VOICE_UPLOAD_BUSY', '请稍后重试。', 429)
        async with service.uploads:
            parser = ReferenceParser(request.headers, bounded_stream(request, ReferenceParser.spool_max_size),
                                     max_files=1, max_fields=3, max_part_size=16384)
            try:
                async with asyncio.timeout(60):
                    form = await parser.parse()
                    if (not parser.complete or set(form) != {'file', 'name', 'reference_text', 'consent_confirmed'}
                            or any(len(form.getlist(k)) != 1 for k in form) or not isinstance(form['file'], UploadFile)):
                        raise AppError('VOICE_UNEXPECTED_FIELD', '音色上传字段不完整或重复。', 422)
                    audio = await form['file'].read(MAX_REFERENCE_BYTES + 1)
                return await service.register(actor, form['name'], form['reference_text'],
                                              form['consent_confirmed'] == 'true', audio)
            except (MultiPartException, MultipartParseError):
                raise AppError('VOICE_MULTIPART_INVALID', '上传格式无效。', 422) from None
            except TimeoutError:
                raise AppError('VOICE_UPLOAD_TIMEOUT', '上传超时。', 408) from None
            finally:
                for file in parser._files_to_close_on_error:
                    file.close()

    @app.delete('/v1/voice/profiles/{profile_id}')
    async def delete(request: Request, profile_id: str):
        return await service.delete(service.authenticate(request.headers), profile_id)

    @app.post('/v1/voice/tts/stream')
    async def tts(request: Request):
        actor = service.authenticate(request.headers)
        try:
            async with asyncio.timeout(30):
                payload = b''.join([part async for part in bounded_stream(request, 256 * 1024)])
            body = SpeechRequest.model_validate_json(payload)
        except (ValidationError, TimeoutError):
            raise AppError('TTS_BODY_INVALID', '合成请求格式无效或已超时。', 422) from None
        if not body.text.strip():
            raise AppError('TTS_TEXT_INVALID', '合成文字不能为空。', 422)
        return await stream_http(request, service, actor, body.text.strip(), body.profile_id)

    @app.websocket('/v1/voice/tts/stream/ws')
    async def realtime(websocket: WebSocket):
        try:
            actor = service.authenticate(websocket.headers)
        except AppError:
            await websocket.close(code=1008)
            return
        if websocket.query_params or websocket.headers.get('origin'):
            await websocket.close(code=1008)
            return
        protocol = REALTIME_PROTOCOL_VERSION if REALTIME_PROTOCOL_VERSION in websocket.scope.get('subprotocols', []) else None
        await RealtimeSession(websocket, service.config, service.slots, service, actor).run(protocol)

    return app
