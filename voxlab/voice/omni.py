"""vLLM-Omni 0.26 transport. No downstream events or gateway profile state."""

import asyncio
import json
from .protocol import _bearer_header, _bounded_cleanup, _acquire_slot, REALTIME_CHANNELS

try:
    from websockets.asyncio.client import connect as _connect

    class websocket_connect(_connect):
        def process_redirect(self, exc):
            # Never forward the private credential to a redirected origin.
            return exc
except ImportError:
    websocket_connect = None


class UpstreamCancelled(Exception):
    pass


class UpstreamError(Exception):
    pass


async def acquire(owner, slots, timeout):
    await _acquire_slot(slots, timeout)
    owner.slot_held = True


def release(owner, slots):
    if owner.slot_held:
        owner.slot_held = False
        slots.release()


async def connect(settings, key, connector):
    url = settings.voxcpm_base_url.rstrip('/') + settings.voxcpm_ws_path
    url = url.replace('http', 'ws', 1)
    return await connector(
        url,
        additional_headers=_bearer_header(key),
        proxy=None,
        # The dedicated upstream is loopback. Deflating a 338 kB data URI
        # holds the event loop before input.text can even be sent.
        compression=None,
        open_timeout=settings.timeout_seconds,
        close_timeout=settings.queue_timeout_seconds,
        ping_interval=20,
        ping_timeout=20,
        max_size=4 * 1024 * 1024,
    )


async def configure(socket, settings, voice, engine_id, session_id):
    await socket.send(
        json.dumps(
            {
                **voice,
                'type': 'session.config',
                'max_new_tokens': settings.max_new_tokens,
                'stream_audio': True,
                'request_id': engine_id,
                'session_id': session_id,
            },
            ensure_ascii=False,
        )
    )


async def segment(socket, settings, text, request_id, utterance):
    await socket.send(
        json.dumps(
            {'type': 'input.text', 'text': text, 'request_id': request_id, 'sequence_id': 0},
            ensure_ascii=False,
        )
    )
    await socket.send(json.dumps({'type': 'input.done', 'request_id': request_id}))
    started = finished = False
    size, pending = 0, b''
    while True:
        raw = await socket.recv()
        if isinstance(raw, bytes):
            if not raw or not started or finished:
                raise ValueError('Unexpected upstream PCM frame')
            size += len(raw)
            data = pending + raw
            aligned = len(data) // 2 * 2
            if aligned:
                yield data[:aligned]
            pending = data[aligned:]
            continue
        event = json.loads(raw)
        if not isinstance(event, dict) or not isinstance(event.get('type'), str):
            raise ValueError('Malformed upstream event')
        kind = event['type']
        if kind in ('speech.cancelled', 'session.cancelled'):
            raise UpstreamCancelled
        if kind == 'error':
            raise UpstreamError
        if kind not in ('audio.start', 'audio.done', 'session.done'):
            continue
        if (
            event.get('request_id') not in (None, request_id)
            or event.get('utterance_index') != utterance
            or event.get('error', False) is not False
            or event.get('status', 'completed') != 'completed'
        ):
            raise ValueError('Unexpected upstream speech event')
        if kind == 'session.done':
            if not finished or event.get('total_sentences') != 1:
                raise ValueError('Incomplete upstream utterance')
            return
        if event.get('sentence_index') != 0 or finished:
            raise ValueError('Unexpected upstream sentence')
        if kind == 'audio.start':
            if (
                started
                or event.get('format') != 'pcm'
                or event.get('channels', 1) != REALTIME_CHANNELS
                or event.get('sample_rate') != settings.sample_rate
            ):
                raise ValueError('Invalid audio format')
            started = True
        else:
            if (
                not started
                or pending
                or not size
                or event.get('error') is not False
                or event.get('total_bytes') != size
            ):
                raise ValueError('Incomplete upstream audio')
            finished = True


async def cancel(socket, cancel_id):
    await socket.send(json.dumps({'type': 'input.cancel', 'request_id': cancel_id}))
    while True:
        raw = await socket.recv()
        if isinstance(raw, bytes):
            continue
        event = json.loads(raw)
        if (
            event.get('type') == 'speech.cancelled'
            and event.get('request_id') == cancel_id
            and event.get('cancellation_acknowledged') is True
        ):
            return
        if event.get('type') == 'error':
            raise UpstreamError


async def close(socket, timeout, cancel_id=None):
    deadline = asyncio.get_running_loop().time() + timeout
    acknowledged = False
    if cancel_id is not None:
        acknowledged = await _bounded_cleanup(cancel(socket, cancel_id), min(0.5, timeout / 2))
    closed = await _bounded_cleanup(socket.close(), deadline - asyncio.get_running_loop().time())
    if not closed:
        transport = getattr(socket, 'transport', None)
        if transport is not None:
            transport.abort()
    return acknowledged
