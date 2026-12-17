"""Bounded incremental text/PCM session; no VoiceBox service dependency."""
from __future__ import annotations
import asyncio
import json
import os
from dataclasses import dataclass, field
from typing import Any
from anyio import CancelScope
from fastapi import HTTPException, WebSocket, WebSocketDisconnect
from starlette.websockets import WebSocketState
from . import omni
from .omni import websocket_connect
from .protocol import (REALTIME_PROTOCOL_VERSION, REALTIME_ENCODING, REALTIME_CHANNELS,
                       MAX_APPEND_CHARS, _voxcpm2_speech_input, _tts_sentence_chunks,
                       _bounded_cleanup)
from .settings import TTSSettings
from ..errors import AppError

_IDLE_LEASE_SECONDS = 1.0


class _RequestStopped(Exception):
    """The request already emitted its terminal error or was cancelled."""


@dataclass(slots=True)
class _RealtimeRequest:
    request_id: str
    upstream: Any
    text_queue: asyncio.Queue[str | None]
    input_sequence_id: int = -1
    audio_sequence_id: int = 0
    audio_started: bool = False
    committed: bool = False
    cancelled: bool = False
    total_audio_bytes: int = 0
    total_text_chars: int = 0
    buffered_text: str = ""
    first_segment_queued: bool = False
    worker: asyncio.Task[None] | None = None
    generation: int = 0
    deadline: float | None = None
    slot_held: bool = False
    terminal: bool = False
    cleanup_task: asyncio.Task[None] | None = None
    upstream_cancel_ack: bool = False
    commit_ready: asyncio.Event = field(default_factory=asyncio.Event)
    engine_id: str = field(default_factory=lambda: 'vox-' + os.urandom(16).hex())
    engine_chunk: str | None = None
    utterance: int = 0
    segment_count: int = 0


class RealtimeSession:
    """Bridge the incremental text protocol to a private vLLM-Omni socket."""

    def __init__(
        self,
        websocket: WebSocket,
        settings: TTSSettings,
        tts_slots: asyncio.Semaphore,
        service,
        actor,
    ) -> None:
        self.websocket = websocket
        self.settings = settings
        self.tts_slots = tts_slots
        self.service = service
        self.actor = actor
        self._send_lock = asyncio.Lock()
        self._configured = False
        self._profile_id: str | None = None
        self._voice: dict[str, str] | None = None
        self._session_id = ""
        self._active: _RealtimeRequest | None = None
        self._closed = False
        self._server_sequence = 0
        self._generation = 0
        self._content_queue: asyncio.Queue[tuple[int, dict[str, Any]]] = asyncio.Queue(maxsize=16)
        self._content_worker: asyncio.Task[None] | None = None
        self._content_operation: asyncio.Task[bool] | None = None
        self._cleanup_tasks: set[asyncio.Task[None]] = set()
        self._finished_requests: set[str] = set()

    def check_access(self):
        self.service.check(self.actor, self._profile_id)

    def _forget_voice(self):
        self._configured = False
        self._voice = None
        self._profile_id = None

    async def revoke(self, reason='access_revoked'):
        try:
            await self._cancel_active(reason=reason, notify=True)
        finally:
            self._closed = True
            self._forget_voice()
            await _bounded_cleanup(self.websocket.close(code=1008), self.settings.queue_timeout_seconds)

    async def _watch_access(self):
        while not self._closed:
            await asyncio.sleep(0.1)
            try:
                self.check_access()
            except AppError:
                await self.revoke()
                return

    async def run(self, subprotocol: str | None = None) -> None:
        self.service.sessions.add(self)
        watcher = asyncio.create_task(self._watch_access())
        try:
            if subprotocol is None:
                await self.websocket.accept()
            else:
                await self.websocket.accept(subprotocol=subprotocol)
            await self._send_event(
                "session.ready",
                protocol_version=REALTIME_PROTOCOL_VERSION,
                supported_client_events=[
                    "session.configure",
                    "text.append",
                    "text.commit",
                    "speech.cancel",
                    "session.close",
                ],
                emitted_server_events=[
                    "session.configured",
                    "request.accepted",
                    "text.appended",
                    "text.committed",
                    "audio.start",
                    "audio.chunk",
                    "audio.end",
                    "session.done",
                    "playback.clear",
                    "speech.cancelled",
                    "error",
                ],
                audio={
                    "encoding": REALTIME_ENCODING,
                    "sample_rate": self.settings.sample_rate,
                    "channels": REALTIME_CHANNELS,
                },
            )
            self._content_worker = asyncio.create_task(self._process_content())
            while True:
                message = await self.websocket.receive()
                if message.get("type") == "websocket.disconnect":
                    break
                raw = message.get("text")
                if raw is None:
                    await self._send_error("Control messages must be JSON text frames")
                    continue
                if len(raw) > 131072:
                    await self._fail_request(self._active, 'Control message is too large')
                    continue
                try:
                    event = json.loads(raw)
                    if not isinstance(event, dict):
                        raise ValueError("Control event must be a JSON object")
                    event_type = event.get("type")
                    if event_type in {"speech.cancel", "input.cancel", "session.close"}:
                        if await self._handle_event(event):
                            break
                    else:
                        try:
                            self._content_queue.put_nowait((self._generation, event))
                        except asyncio.QueueFull:
                            await self._fail_request(self._active, "Realtime voice control queue is busy")
                except WebSocketDisconnect:
                    raise
                except (TypeError, ValueError, json.JSONDecodeError) as exc:
                    await self._send_error(str(exc))
                except Exception:
                    await self._send_error("Realtime voice request failed")
        except WebSocketDisconnect:
            pass
        finally:
            self._closed = True
            # The ASGI connection scope can be cancelled as soon as the peer
            # disconnects. Finish releasing its synthesis work and slot.
            with CancelScope(shield=True):
                watcher.cancel()
                await asyncio.gather(watcher, return_exceptions=True)
                self.service.sessions.discard(self)
                await self._cancel_active(reason="client_disconnected", notify=False)
                if self._content_worker is not None:
                    self._content_worker.cancel()
                    await asyncio.gather(self._content_worker, return_exceptions=True)
                if self._cleanup_tasks:
                    await asyncio.gather(*tuple(self._cleanup_tasks), return_exceptions=True)
                self._forget_voice()
                if getattr(self.websocket, "application_state", None) is not WebSocketState.DISCONNECTED:
                    try:
                        await _bounded_cleanup(self.websocket.close(), self.settings.queue_timeout_seconds)
                    except Exception:
                        pass

    async def _process_content(self) -> None:
        try:
            while True:
                generation, event = await self._content_queue.get()
                if generation != self._generation:
                    continue
                operation = asyncio.create_task(self._handle_event(event))
                self._content_operation = operation
                try:
                    await operation
                except asyncio.CancelledError:
                    if asyncio.current_task().cancelling():
                        raise
                except _RequestStopped:
                    pass
                except WebSocketDisconnect:
                    raise
                except HTTPException as exc:
                    await self._send_error(str(exc.detail), request_id=event.get("request_id"))
                except (TypeError, ValueError) as exc:
                    await self._send_error(str(exc), request_id=event.get("request_id"))
                except Exception:
                    await self._send_error("Realtime voice request failed", request_id=event.get("request_id"))
                finally:
                    if self._content_operation is operation:
                        self._content_operation = None
        except WebSocketDisconnect:
            self._closed = True

    async def _handle_event(self, event: dict[str, Any]) -> bool:
        self.check_access()
        event_type = event.get("type")
        event_type = {
            "session.config": "session.configure",
            "input.text": "text.append",
            "input.done": "text.commit",
            "input.cancel": "speech.cancel",
        }.get(event_type, event_type)
        if event_type == "session.configure":
            await self._configure(event)
        elif event_type == "text.append":
            await self._append_text(event)
        elif event_type == "text.commit":
            await self._commit_text(event)
        elif event_type == "speech.cancel":
            await self._cancel_active(
                reason=str(event.get("reason") or "client_requested"),
                notify=True,
                expected_request_id=event.get("request_id"),
            )
        elif event_type == "session.close":
            await self._cancel_active(reason="session_closed", notify=True)
            return True
        else:
            raise ValueError(f"Unsupported realtime audio event: {event_type}")
        return False

    async def _configure(self, event: dict[str, Any]) -> None:
        # A failed transition must never let queued input fall back to an old voice.
        self._forget_voice()
        if self._active is not None:
            await self._fail_request(self._active, 'Cannot reconfigure while a speech request is active')
            return
        profile = event.get('profile_id')
        if profile is not None and (not isinstance(profile, str) or not 1 <= len(profile.strip()) <= 128):
            raise ValueError('Invalid profile_id')
        if set(event) - {'type', 'profile_id', 'session_id', 'audio'}:
            raise ValueError('Unsupported session configuration field')
        requested_audio = event.get("audio", {})
        if not isinstance(requested_audio, dict):
            raise ValueError('Invalid audio configuration')
        if (
            requested_audio.get("encoding", REALTIME_ENCODING) != REALTIME_ENCODING
            or int(requested_audio.get("channels", REALTIME_CHANNELS)) != REALTIME_CHANNELS
        ):
            raise ValueError("Only mono pcm_s16le output is currently supported")
        requested_rate = int(requested_audio.get("sample_rate", self.settings.sample_rate))
        if requested_rate != self.settings.sample_rate:
            raise ValueError(
                f"Only {self.settings.sample_rate} Hz output is currently supported"
            )
        try:
            voice = await asyncio.to_thread(self.service.voice, self.actor, profile)
            self.service.check(self.actor, profile)
        except AppError as exc:
            raise ValueError(exc.message) from None
        if self._closed:
            raise _RequestStopped()
        self._profile_id = profile
        self._voice = voice
        self._session_id = str(event.get("session_id") or os.urandom(12).hex())
        await self._send_event(
            "session.configured",
            session_id=self._session_id,
            audio={
                "encoding": REALTIME_ENCODING,
                "sample_rate": self.settings.sample_rate,
                "channels": REALTIME_CHANNELS,
            },
        )
        self._configured = not self._closed

    async def _validate_text(self, request, parts):
        segments = [_voxcpm2_speech_input(text) for text in parts]
        if segments:
            try:
                await self.service.validate_segments(self.actor, self._profile_id, segments, request.segment_count)
            except AppError as exc:
                await self._fail_request(request, exc.message)
                raise _RequestStopped() from None
            if request.cancelled or self._active is not request:
                raise _RequestStopped()
            request.segment_count += len(segments)
        return segments

    async def _append_text(self, event: dict[str, Any]) -> None:
        if not self._configured:
            raise ValueError("Send session.configure before text.append")
        text = event.get("text")
        if not isinstance(text, str) or not text or len(text) > MAX_APPEND_CHARS:
            raise ValueError(f"text.append requires 1-{MAX_APPEND_CHARS} characters")
        request_id = str(event.get("request_id") or f"voice-tts-{self._session_id}")
        sequence_id = int(event.get("sequence_id", 0))
        request = self._active
        first_append = request is None
        if request is not None and request.request_id != request_id:
            raise ValueError(
                f"Request {request.request_id} is active; cancel or commit it before {request_id}"
            )
        if request_id in self._finished_requests or (request is not None and (request.committed or request.terminal)):
            raise ValueError("The speech request no longer accepts text")
        if sequence_id <= (-1 if request is None else request.input_sequence_id):
            raise ValueError("text.append sequence_id must increase monotonically")
        if first_append:
            request = self._new_request(request_id)
        request.total_text_chars += len(text)
        if request.total_text_chars > self.settings.max_text_chars:
            await self._fail_request(request, 'TTS text exceeds the configured size limit')
            raise _RequestStopped()
        request.input_sequence_id = sequence_id
        request.buffered_text += text
        ready, request.buffered_text = _tts_sentence_chunks(
            request.buffered_text,
            max_chars=self.settings.tts_chunk_chars,
            first_clause=not request.first_segment_queued,
        )
        ready = await self._validate_text(request, ready)
        if first_append:
            await self._start_request(request, connect_now=bool(ready))
        if ready:
            await self._enqueue_text(request, ready)
            request.first_segment_queued = True
        await self._send_event(
            "text.appended",
            request_id=request_id,
            input_sequence_id=sequence_id,
            queued_tts_chunks=request.text_queue.qsize(),
        )

    async def _commit_text(self, event: dict[str, Any]) -> None:
        if not self._configured:
            raise ValueError("Send session.configure before text.commit")
        request = self._active
        request_id = str(event.get("request_id") or f"voice-tts-{self._session_id}")
        self._validate_request_id(request_id)
        if request is None:
            if request_id in self._finished_requests:
                return
            # A configured empty request has no upstream or inference lease.
            request = self._new_request(request_id)
            await self._send_event("request.accepted", request_id=request_id)
        elif event.get("request_id") is not None and request_id != request.request_id:
            raise ValueError(f"Request {request_id} is not active")
        if request.committed:
            return
        final_chunk = request.buffered_text.strip()
        tail = await self._validate_text(request, [final_chunk] if final_chunk else [])
        await self._enqueue_text(request, tail + [None])
        request.committed = True
        request.buffered_text = ""
        try:
            await self._send_event(
                "text.committed",
                request_id=request.request_id,
                input_sequence_id=request.input_sequence_id,
                queued_tts_chunks=max(0, request.text_queue.qsize() - 1),
            )
            request.commit_ready.set()
            if request.worker is None:
                await self._complete_request(request)
        except Exception:
            await self._fail_request(request, "Realtime voice commit failed")
            raise _RequestStopped() from None

    async def _enqueue_text(self, request: _RealtimeRequest, chunks: list[str | None]) -> None:
        try:
            # One admission budget, not a fresh timeout for every chunk.
            deadline = asyncio.get_running_loop().time() + self.settings.queue_timeout_seconds
            if request.deadline is not None:
                deadline = min(deadline, request.deadline)
            async with asyncio.timeout_at(deadline):
                for chunk in chunks:
                    if request.cancelled or self._active is not request:
                        raise _RequestStopped()
                    await request.text_queue.put(chunk)
        except TimeoutError:
            await self._fail_request(request, "VoxCPM2 realtime text queue timed out")
            raise _RequestStopped() from None

    def _validate_request_id(self, request_id: str) -> None:
        if not 1 <= len(request_id) <= 128 or (request_id not in self._finished_requests and len(self._finished_requests) >= 1024):
            raise ValueError('Invalid request ID or session request limit reached')

    def _new_request(self, request_id: str) -> _RealtimeRequest:
        self._validate_request_id(request_id)
        self._active = _RealtimeRequest(request_id, None, asyncio.Queue(maxsize=16), generation=self._generation)
        return self._active

    async def _open_upstream(self, request: _RealtimeRequest) -> None:
        self.check_access()
        if websocket_connect is None or self._voice is None:
            raise ValueError("VoxCPM2 realtime support or voice configuration is unavailable")
        # A resumed request also charges queueing and setup to its original deadline.
        async with asyncio.timeout_at(request.deadline):
            await omni.acquire(request, self.tts_slots, self.settings.queue_timeout_seconds)
        if request.deadline is None:
            request.deadline = asyncio.get_running_loop().time() + self.settings.timeout_seconds
        async with asyncio.timeout_at(request.deadline) as handshake:
            self.check_access()
            key = (await self.service.authenticated_upstream_key()
                   if self.settings.managed_auth else self.settings.voxcpm_api_key)
            upstream = await omni.connect(self.settings, key, websocket_connect)
            if request.cancelled or self._active is not request:
                await self._close_socket(upstream)
                raise _RequestStopped()
            request.upstream = upstream
            request.utterance = 0
            if handshake.expired() or asyncio.get_running_loop().time() >= request.deadline:
                raise TimeoutError
            self.check_access()
            await omni.configure(upstream, self.settings, self._voice, request.engine_id, self._session_id)

    async def _start_request(self, request: _RealtimeRequest, *, connect_now: bool) -> None:
        draft_deadline = asyncio.get_running_loop().time() + self.settings.timeout_seconds
        try:
            # Preserve admission-before-ack for an immediately speakable first append.
            if connect_now:
                await self._open_upstream(request)
            request.worker = asyncio.create_task(
                self._run_request(request, draft_deadline), name=f"voxcpm2-realtime:{request.request_id}"
            )
            await self._send_event("request.accepted", request_id=request.request_id)
        except asyncio.CancelledError:
            request.cancelled = True
            await self._cleanup_request(request)
            raise
        except TimeoutError:
            await self._fail_request(request, "VoxCPM2 realtime upstream timed out")
            raise _RequestStopped() from None
        except HTTPException:
            # A commit may already be queued behind the denied append.
            self._invalidate(request)
            await self._cleanup_request(request)
            raise
        except _RequestStopped:
            await self._cleanup_request(request)
            raise
        except Exception:
            await self._fail_request(request, "VoxCPM2 realtime upstream is unavailable")
            raise _RequestStopped() from None

    async def _run_request(self, request: _RealtimeRequest, draft_deadline: float) -> None:
        try:
            async with asyncio.timeout_at(request.deadline or draft_deadline):
                first = await request.text_queue.get()
            if first is not None and request.upstream is None:
                await self._open_upstream(request)
            async with asyncio.timeout_at(request.deadline or draft_deadline):
                await self._generate_request(request, first)
        except asyncio.CancelledError:
            raise
        except _RequestStopped:
            pass
        except HTTPException as exc:
            await self._fail_request(request, str(exc.detail))
        except AppError:
            if self._active is request:
                await self.revoke()
        except TimeoutError:
            await self._fail_request(request, "VoxCPM2 realtime upstream timed out")
        except Exception:
            await self._fail_request(request, "VoxCPM2 realtime upstream disconnected")
        finally:
            if self._active is request:
                self._active = None
            await self._cleanup_request(request)

    async def _next_segment(self, request: _RealtimeRequest) -> str | None:
        try:
            async with asyncio.timeout(_IDLE_LEASE_SECONDS):
                return await request.text_queue.get()
        except TimeoutError:
            # The engine acknowledged the last segment. Relinquish capacity now,
            # even if the idle socket takes longer to finish its close handshake.
            upstream, request.upstream = request.upstream, None
            self._release_slot(request)
            closing = asyncio.create_task(self._close_socket(upstream))
            self._cleanup_tasks.add(closing)
            closing.add_done_callback(self._cleanup_tasks.discard)
        return await request.text_queue.get()

    async def _generate_request(self, request: _RealtimeRequest, chunk_text: str | None) -> None:
        chunk_index = 0
        while chunk_text is not None:
            if request.cancelled or self._closed:
                return
            if request.upstream is None:
                await self._open_upstream(request)
            self.check_access()
            # AsyncOmni.abort selects *all* requests with the same external ID.
            # A client ID is unique only inside its own gateway connection.
            chunk_id = f"{request.engine_id}:{chunk_index}"
            request.engine_chunk = chunk_id
            try:
                async for pcm in omni.segment(request.upstream, self.settings, chunk_text, chunk_id, request.utterance):
                    await self._send_audio(request, pcm)
            except omni.UpstreamCancelled:
                if self._active is request and not request.terminal:
                    await self._cancel_active(reason="upstream_cancelled", notify=True,
                                              expected_request_id=request.request_id)
                return
            except omni.UpstreamError:
                await self._fail_request(request, "VoxCPM2 realtime generation failed")
                return
            request.utterance += 1
            request.engine_chunk = None
            async with self._send_lock:
                if request.cancelled or request.terminal or self._closed or self._active is not request:
                    return
                await self._send_event_locked(
                    "audio.end", request_id=request.request_id,
                    final_audio_sequence_id=request.audio_sequence_id - 1, status="completed",
                )
            chunk_index += 1
            chunk_text = await self._next_segment(request)
        await request.commit_ready.wait()
        await self._complete_request(request)

    async def _complete_request(self, request: _RealtimeRequest) -> None:
        async with asyncio.timeout(self.settings.queue_timeout_seconds):
            async with self._send_lock:
                self.check_access()
                if (request.cancelled or request.terminal or self._closed or self._active is not request
                        or request.generation != self._generation or not request.committed
                        or not request.commit_ready.is_set()):
                    return
                # This is the success linearization point. A cancel that wins
                # before the send lock prevents success; a later clear cannot
                # revive or emit a second terminal for this completed request.
                request.terminal = True
                self._finished_requests.add(request.request_id)
                self._active = None
                await self._send_event_locked(
                    "session.done", request_id=request.request_id, status="completed",
                    final_audio_sequence_id=max(-1, request.audio_sequence_id - 1),
                )

    async def _send_audio(self, request: _RealtimeRequest, pcm: bytes) -> None:
        if not pcm or request.cancelled or self._closed:
            return
        request.total_audio_bytes += len(pcm)
        if request.total_audio_bytes > self.settings.max_audio_bytes:
            raise ValueError("VoxCPM2 upstream exceeded the configured audio limit")
        async with self._send_lock:
            if request.cancelled or self._active is not request or self._closed:
                return
            if not request.audio_started:
                request.audio_started = True
                await self._send_event_locked(
                    "audio.start",
                    request_id=request.request_id,
                    sample_rate=self.settings.sample_rate,
                    channels=REALTIME_CHANNELS,
                    encoding=REALTIME_ENCODING,
                )
            await self._send_event_locked(
                "audio.chunk",
                request_id=request.request_id,
                audio_sequence_id=request.audio_sequence_id,
                byte_length=len(pcm),
                sample_rate=self.settings.sample_rate,
                channels=REALTIME_CHANNELS,
                encoding=REALTIME_ENCODING,
            )
            await self._send_downstream(pcm)
            request.audio_sequence_id += 1

    async def _cancel_active(
        self,
        *,
        reason: str,
        notify: bool,
        expected_request_id: Any = None,
    ) -> None:
        request = self._active
        if request is not None and expected_request_id is not None:
            if str(expected_request_id) != request.request_id:
                raise ValueError(f"Request {expected_request_id} is not active")
        request_id = request.request_id if request is not None else None
        if request is None and expected_request_id is not None:
            request_id = str(expected_request_id)
            self._validate_request_id(request_id)
        if request is None and request_id in self._finished_requests:
            if notify:
                await self._send_event("playback.clear", request_id=request_id,
                                       reason=reason, buffer_cleared=True)
            return
        if request is None and request_id is not None:
            # Priority cancellation can overtake an append still in the
            # content queue. A late commit must not revive it as empty success.
            self._finished_requests.add(request_id)
        self._invalidate(request)
        try:
            if notify:
                await self._send_event(
                    "playback.clear",
                    request_id=request_id,
                    reason=reason,
                    buffer_cleared=True,
                )
        finally:
            if request is not None:
                await self._cleanup_request(request)
        if notify:
            await self._send_event(
                "speech.cancelled",
                request_id=request_id,
                cancellation_acknowledged=True,
                upstream_acknowledged=bool(request and request.upstream_cancel_ack),
                buffer_cleared=True,
            )

    def _invalidate(self, request: _RealtimeRequest | None) -> None:
        if request is not None:
            self._finished_requests.add(request.request_id)
            request.cancelled = True
            request.terminal = True
            request.buffered_text = ""
            while not request.text_queue.empty():
                request.text_queue.get_nowait()
        if request is None or self._active is request:
            self._active = None
            self._generation += 1
            while not self._content_queue.empty():
                self._content_queue.get_nowait()
            operation = self._content_operation
            if operation is not None and operation is not asyncio.current_task() and not operation.done():
                operation.cancel()

    async def _fail_request(self, request: _RealtimeRequest | None, message: str) -> None:
        if request is not None and request.terminal:
            return
        self._invalidate(request)
        try:
            if not self._closed:
                await self._send_event(
                    "playback.clear", request_id=request.request_id if request else None,
                    reason="request_failed", buffer_cleared=True,
                )
                await self._send_error(message, request_id=request.request_id if request else None)
        finally:
            if request is not None:
                await self._cleanup_request(request)

    async def _cleanup_request(self, request: _RealtimeRequest) -> None:
        # The cancellation fence/clear takes the send lock before interrupting a
        # worker, so an in-flight metadata/PCM pair isn't split by clear.
        if request.worker is not None and request.worker is not asyncio.current_task():
            if not request.worker.done():
                request.worker.cancel()
        if request.cleanup_task is None:
            request.cleanup_task = asyncio.create_task(self._close_request(request))
            self._cleanup_tasks.add(request.cleanup_task)
            request.cleanup_task.add_done_callback(self._cleanup_tasks.discard)
        await asyncio.shield(request.cleanup_task)

    def _release_slot(self, request: _RealtimeRequest) -> None:
        omni.release(request, self.tts_slots)

    async def _close_socket(self, upstream, cancel_id: str | None = None) -> bool:
        return await omni.close(upstream, self.settings.queue_timeout_seconds, cancel_id)

    async def _close_request(self, request: _RealtimeRequest) -> None:
        try:
            if request.upstream is not None:
                request.upstream_cancel_ack = await self._close_socket(
                    request.upstream, (request.engine_chunk or request.engine_id) if request.cancelled else None)
        finally:
            self._release_slot(request)

    def _downstream_disconnected(self) -> bool:
        return (self._closed
                or getattr(self.websocket, "application_state", None) is WebSocketState.DISCONNECTED
                or getattr(self.websocket, "client_state", None) is WebSocketState.DISCONNECTED)

    async def _send_downstream(self, data: str | bytes) -> None:
        if isinstance(data, bytes):
            self.check_access()
        # A detected disconnect fences both JSON and PCM, including a close
        # between audio metadata and its binary frame. Other failures propagate.
        if self._downstream_disconnected():
            self._closed = True
            raise WebSocketDisconnect(code=1006)
        try:
            if isinstance(data, bytes):
                await self.websocket.send_bytes(data)
            else:
                await self.websocket.send_text(data)
        except WebSocketDisconnect:
            self._closed = True
            raise
        except RuntimeError as exc:
            if not self._downstream_disconnected():
                raise
            self._closed = True
            raise WebSocketDisconnect(code=1006) from exc

    async def _send_event_locked(self, event_type: str, **payload: Any) -> None:
        self._server_sequence += 1
        body = {
            "type": event_type,
            "protocol_version": REALTIME_PROTOCOL_VERSION,
            "sequence_id": self._server_sequence,
            **payload,
        }
        await self._send_downstream(json.dumps(body, ensure_ascii=False))

    async def _send_event(self, event_type: str, **payload: Any) -> None:
        async with asyncio.timeout(self.settings.queue_timeout_seconds):
            async with self._send_lock:
                await self._send_event_locked(event_type, **payload)

    async def _send_error(self, message: str, *, request_id: Any = None) -> None:
        await self._send_event("error", request_id=request_id, message=message)


