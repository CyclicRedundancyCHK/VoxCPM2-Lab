"""F06 deterministic fault tests; every profile and audio byte is synthetic."""
from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager

import pytest


import voxlab.voice.realtime as gateway
from voxlab.voice.settings import TTSSettings
from types import SimpleNamespace


async def eventually(predicate, timeout=0.3):
    async def wait():
        while not predicate():
            await asyncio.sleep(0.001)
    await asyncio.wait_for(wait(), timeout)


def settings(tmp_path, **overrides):
    values = dict(voxcpm_base_url='http://unused.invalid', timeout_seconds=0.15,
                  queue_timeout_seconds=0.04, max_audio_bytes=1024)
    values.update(overrides)
    values.pop('tts_concurrency', None)
    return TTSSettings(**values)


class FakeService:
    def __init__(self):
        self.sessions = set()
    def check(self, actor, profile_id=None):
        pass
    def voice(self, actor, profile_id=None):
        return {'model':'openbmb/VoxCPM2', 'voice':'default', 'response_format':'pcm'}
    async def validate_segments(self, actor, profile_id, segments, previous=0):
        pass


def make_session(socket, config, slot):
    return gateway.RealtimeSession(socket, config, slot, FakeService(), SimpleNamespace(id='synthetic'))


@pytest.mark.parametrize("reply", ["correct", "wrong_id", "missing"])
def test_wait_for_single_cancel_ack_before_socket_close(tmp_path, reply):
    async def scenario():
        upstream = Upstream()
        current = make_session(Downstream(), settings(tmp_path, queue_timeout_seconds=.15), asyncio.Semaphore(1))
        close = asyncio.create_task(current._close_socket(upstream, "stop-me"))
        await eventually(lambda: bool(upstream.sent))
        await asyncio.sleep(.003)
        assert not upstream.closed
        upstream.responses.put_nowait(b"late pcm")
        if reply != "missing":
            upstream.responses.put_nowait(json.dumps({"type":"speech.cancelled", "cancellation_acknowledged":True,
                                                    "request_id":"stop-me" if reply == "correct" else "another"}))
        assert await close is (reply == "correct")
        assert upstream.close_calls == 1
        assert upstream.sent == [{"type":"input.cancel", "request_id":"stop-me"}]
    asyncio.run(scenario())


class Downstream:
    def __init__(self):
        self.incoming = asyncio.Queue()
        self.frames = []
        self.closed = False

    async def accept(self):
        pass

    async def receive(self):
        return await self.incoming.get()

    async def send_text(self, raw):
        self.frames.append(json.loads(raw))

    async def send_bytes(self, pcm):
        self.frames.append(pcm)

    async def close(self, **kwargs):
        self.closed = True

    def put(self, **event):
        self.incoming.put_nowait({"type": "websocket.receive", "text": json.dumps(event)})

    async def event(self, kind):
        async def find():
            while True:
                matches = [item for item in self.frames if isinstance(item, dict) and item["type"] == kind]
                if matches:
                    return matches[-1]
                await asyncio.sleep(0.001)
        return await asyncio.wait_for(find(), 2)


class Upstream:
    def __init__(self, mode="normal", hang_close=False):
        self.mode = mode
        self.responses = asyncio.Queue()
        self.sent = []
        self.closed = False
        self.close_calls = 0
        self.hang_close = hang_close

    async def send(self, raw):
        event = json.loads(raw)
        self.sent.append(event)
        if event["type"] == self.mode:
            await asyncio.Event().wait()
        if event["type"] == "input.done":
            index = sum(e['type']=='input.done' for e in self.sent) - 1
            sentence = {'utterance_index':index,'sentence_index':0}
            if self.mode in {"normal", "stall_after_pcm", "missing_done"}:
                self.responses.put_nowait(json.dumps({**sentence, "type":"audio.start", "format":"pcm", "sample_rate":48000}))
                self.responses.put_nowait(b"\x00\x00")
            if self.mode in {"normal", "missing_done"}:
                self.responses.put_nowait(json.dumps({**sentence, "type":"audio.done", "error":False, "total_bytes":2}))
            if self.mode == "normal":
                self.responses.put_nowait(json.dumps({"type":"session.done", "utterance_index":index, "total_sentences":1}))

    async def recv(self):
        if self.mode == "trickle":
            await asyncio.sleep(0.005)
            # Valid non-terminal traffic must not extend the total deadline.
            return '{"type":"session.progress"}'
        return await self.responses.get()

    async def close(self):
        self.close_calls += 1
        if self.hang_close:
            await asyncio.Event().wait()
        self.closed = True


@asynccontextmanager
async def realtime(configured, monkeypatch, upstream, connector=None):
    async def connect(*args, **kwargs):
        return upstream
    monkeypatch.setattr(gateway, "websocket_connect", connector or connect)
    client = Downstream()
    slot = asyncio.Semaphore(1)
    session = make_session(client, configured, slot)
    task = asyncio.create_task(session.run())
    try:
        await client.event("session.ready")
        client.put(type="session.configure", profile_id="synthetic")
        await client.event("session.configured")
        yield session, client, slot
    finally:
        client.incoming.put_nowait({"type": "websocket.disconnect"})
        await asyncio.wait_for(task, 2)


def test_only_first_streaming_clause_starts_before_the_sentence_finishes(tmp_path, monkeypatch):
    async def scenario():
        upstream = Upstream()
        async with realtime(settings(tmp_path, timeout_seconds=2), monkeypatch, upstream) as (_, client, _):
            client.put(type='text.append', request_id='r1', sequence_id=0, text='我们先把窗边')
            await client.event('text.appended')
            assert not any(e['type'] == 'input.text' for e in upstream.sent)
            client.put(type='text.append', request_id='r1', sequence_id=1, text='那盆植物移到桌上，')
            await client.event('audio.end')
            assert any(isinstance(frame, bytes) for frame in client.frames)
            client.put(type='text.append', request_id='r1', sequence_id=2, text='然后仔细看看每一片叶子的颜色，')
            client.put(type='text.append', request_id='r1', sequence_id=3, text='把它写下来。')
            client.put(type='text.commit', request_id='r1')
            done = await client.event('session.done')
            assert done['status'] == 'completed' and done['final_audio_sequence_id'] == 1
            assert [e['text'] for e in upstream.sent if e['type'] == 'input.text'] == [
                '我们先把窗边那盆植物移到桌上，', '然后仔细看看每一片叶子的颜色，把它写下来。',
            ]
    asyncio.run(scenario())


def test_draft_deadline_is_fixed_and_uses_no_inference(tmp_path, monkeypatch):
    async def scenario():
        upstream = Upstream()
        config = settings(tmp_path, timeout_seconds=.30)
        async with realtime(config, monkeypatch, upstream) as (session, client, slot):
            client.put(type='text.append', request_id='draft', sequence_id=0, text='早上')
            await client.event('text.appended')
            assert slot._value == 1 and not upstream.sent
            await asyncio.sleep(.18)
            client.put(type='text.append', request_id='draft', sequence_id=1, text='好')
            error = await asyncio.wait_for(client.event('error'), .22)
            assert error['request_id'] == 'draft' and session._active is None
            assert slot._value == 1 and not upstream.sent and not upstream.close_calls
    asyncio.run(scenario())


def test_whitespace_commit_or_draft_cancel_does_not_acquire_a_busy_slot(tmp_path, monkeypatch):
    async def scenario():
        upstream = Upstream()
        async with realtime(settings(tmp_path, timeout_seconds=2), monkeypatch, upstream) as (_, client, slot):
            await slot.acquire()
            try:
                client.put(type='text.append', request_id='empty', sequence_id=0, text='   ')
                await client.event('text.appended')
                client.put(type='text.commit', request_id='empty')
                done = await client.event('session.done')
                assert done['final_audio_sequence_id'] == -1
                client.put(type='text.commit', request_id='empty')
                client.put(type='text.append', request_id='cancel', sequence_id=0, text='明天')
                await eventually(lambda: any(isinstance(e, dict) and e.get('request_id') == 'cancel'
                                             and e['type'] == 'text.appended' for e in client.frames))
                client.put(type='speech.cancel', request_id='cancel')
                await client.event('speech.cancelled')
                assert sum(e['type'] == 'session.done' for e in client.frames) == 1
                assert not upstream.sent and slot._value == 0
            finally:
                slot.release()
    asyncio.run(scenario())


def test_idle_reconnect_preserves_voice_sequence_and_original_deadline(tmp_path, monkeypatch):
    async def scenario():
        monkeypatch.setattr(gateway, '_IDLE_LEASE_SECONDS', .05)
        upstreams = []
        async def connect(*args, **kwargs):
            upstream = Upstream()
            upstreams.append(upstream)
            return upstream
        async with realtime(settings(tmp_path, timeout_seconds=2), monkeypatch, None, connect) as (session, client, slot):
            session._voice.update(ref_audio='synthetic-reference', ref_text='synthetic')
            client.put(type='text.append', request_id='r', sequence_id=0, text='开始。继续。')
            await eventually(lambda: sum(isinstance(e, bytes) for e in client.frames) == 2)
            deadline = session._active.deadline
            await eventually(lambda: slot._value == 1 and upstreams[0].closed)
            assert len(upstreams) == 1
            client.put(type='text.append', request_id='r', sequence_id=1, text='结束。')
            await eventually(lambda: sum(isinstance(e, bytes) for e in client.frames) == 3)
            assert session._active.deadline == deadline
            client.put(type='text.commit', request_id='r')
            done = await client.event('session.done')
            assert done['final_audio_sequence_id'] == 2
            events = [e for e in client.frames if isinstance(e, dict)]
            for kind in ('request.accepted', 'audio.start', 'session.done'):
                assert sum(e['type'] == kind for e in events) == 1
            assert [e['audio_sequence_id'] for e in events if e['type'] == 'audio.chunk'] == [0, 1, 2]
            assert [u.sent[0] for u in upstreams] == [upstreams[0].sent[0]] * 2
            assert upstreams[1].sent[0]['ref_audio'] == 'synthetic-reference'
            internal = upstreams[0].sent[0]['request_id']
            assert internal and internal != 'r' and done['request_id'] == 'r'
            for kind in ('input.text', 'input.done'):
                assert [e['request_id'] for u in upstreams for e in u.sent if e['type'] == kind] == [
                    f'{internal}:0', f'{internal}:1', f'{internal}:2']
    asyncio.run(scenario())


def test_cancel_during_resume_closes_late_socket_without_releasing_another_request(tmp_path, monkeypatch):
    async def scenario():
        monkeypatch.setattr(gateway, '_IDLE_LEASE_SECONDS', .025)
        first, late = Upstream(), Upstream()
        connecting, finish = asyncio.Event(), asyncio.Event()
        async def connect(*args, **kwargs):
            if not first.closed:
                return first
            connecting.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                await finish.wait()
                return late
        async with realtime(settings(tmp_path, timeout_seconds=2), monkeypatch, None, connect) as (_, client, slot):
            client.put(type='text.append', request_id='r', sequence_id=0, text='已经读完。')
            await eventually(lambda: first.closed)
            client.put(type='text.append', request_id='r', sequence_id=1, text='下一段。')
            await asyncio.wait_for(connecting.wait(), 1)
            client.put(type='speech.cancel', request_id='r')
            await client.event('speech.cancelled')
            await slot.acquire()
            finish.set()
            try:
                await eventually(lambda: late.closed)
                assert not late.sent and slot._value == 0
                clear = next(i for i, frame in enumerate(client.frames)
                             if isinstance(frame, dict) and frame['type'] == 'playback.clear')
                assert not any(isinstance(e, bytes) for e in client.frames[clear:])
                assert not any(isinstance(e, dict) and e['type'] == 'session.done' for e in client.frames)
            finally:
                slot.release()
    asyncio.run(scenario())


def test_resume_queue_wait_expires_at_first_inference_deadline(tmp_path, monkeypatch):
    async def scenario():
        monkeypatch.setattr(gateway, '_IDLE_LEASE_SECONDS', .025)
        upstream = Upstream()
        config = settings(tmp_path, timeout_seconds=.32, queue_timeout_seconds=1)
        async with realtime(config, monkeypatch, upstream) as (session, client, slot):
            client.put(type='text.append', request_id='r', sequence_id=0, text='先读这句。')
            await eventually(lambda: upstream.closed)
            deadline = session._active.deadline
            await slot.acquire()
            try:
                client.put(type='text.append', request_id='r', sequence_id=1, text='接着读。')
                async with asyncio.timeout_at(deadline + .12):
                    error = await client.event('error')
                assert 'timed out' in error['message'] and error['request_id'] == 'r'
                assert slot._value == 0 and upstream.close_calls == 1
            finally:
                slot.release()
    asyncio.run(scenario())


def test_busy_first_append_and_pipelined_commit_cannot_complete_empty(tmp_path, monkeypatch):
    async def scenario():
        upstream = Upstream()
        async with realtime(settings(tmp_path, timeout_seconds=2), monkeypatch, upstream) as (_, client, slot):
            await slot.acquire()
            try:
                client.put(type='text.append', request_id='busy', sequence_id=0, text='开始。')
                client.put(type='text.commit', request_id='busy')
                assert (await client.event('error'))['request_id'] == 'busy'
                client.put(type='text.commit', request_id='busy')
                client.put(type='text.commit', request_id='next')
                await eventually(lambda: any(isinstance(e, dict) and e['type'] == 'session.done'
                                             and e['request_id'] == 'next' for e in client.frames))
                assert [e['request_id'] for e in client.frames if e['type'] == 'session.done'] == ['next']
                assert not upstream.sent and slot._value == 0
            finally:
                slot.release()
    asyncio.run(scenario())


def test_slow_idle_close_allows_resume_without_releasing_its_new_slot(tmp_path, monkeypatch):
    async def scenario():
        monkeypatch.setattr(gateway, '_IDLE_LEASE_SECONDS', .025)
        close_started, close_allowed = asyncio.Event(), asyncio.Event()
        class SlowClose(Upstream):
            async def close(self):
                close_started.set()
                await close_allowed.wait()
                await super().close()

        first, second = SlowClose(), Upstream('silent')
        sockets = iter((first, second))
        async def connect(*args, **kwargs):
            return next(sockets)
        config = settings(tmp_path, timeout_seconds=2, queue_timeout_seconds=1)
        async with realtime(config, monkeypatch, None, connect) as (_, client, slot):
            client.put(type='text.append', request_id='r', sequence_id=0, text='第一句。')
            await asyncio.wait_for(close_started.wait(), 1)
            assert slot._value == 1
            client.put(type='text.append', request_id='r', sequence_id=1, text='第二句。')
            await eventually(lambda: any(e['type'] == 'input.done' for e in second.sent))
            close_allowed.set()
            await eventually(lambda: first.closed)
            assert slot._value == 0 and not second.closed
            client.put(type='speech.cancel', request_id='r')
            await client.event('speech.cancelled')
            assert slot._value == 1 and second.closed
    asyncio.run(scenario())


def test_late_resume_handshake_cannot_send_voice_or_audio_after_expiry(tmp_path, monkeypatch):
    async def scenario():
        monkeypatch.setattr(gateway, '_IDLE_LEASE_SECONDS', .025)
        first, late = Upstream(), Upstream()
        async def connect(*args, **kwargs):
            if not first.closed:
                return first
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                return late
        async with realtime(settings(tmp_path, timeout_seconds=.24), monkeypatch, None, connect) as (_, client, slot):
            client.put(type='text.append', request_id='r', sequence_id=0, text='第一句。')
            await eventually(lambda: first.closed)
            client.put(type='text.append', request_id='r', sequence_id=1, text='第二句。')
            error = await client.event('error')
            assert 'timed out' in error['message']
            await eventually(lambda: late.closed and slot._value == 1)
            assert all(e['type'] in {'input.cancel', 'session.cancel'} for e in late.sent)
            assert sum(isinstance(e, bytes) for e in client.frames) == 1
    asyncio.run(scenario())


@pytest.mark.parametrize("mode", ["silent", "stall_after_pcm", "missing_done", "trickle", "session.config", "input.text", "input.done"])
def test_realtime_total_deadline_terminates_faults(tmp_path, monkeypatch, mode):
    async def scenario():
        upstream = Upstream(mode)
        async with realtime(settings(tmp_path), monkeypatch, upstream) as (session, client, slot):
            client.put(type="text.append", request_id="r1", sequence_id=0, text="Synthetic.")
            client.put(type="text.commit", request_id="r1")
            error = await client.event("error")
            assert "timed out" in error["message"]
            assert error["request_id"] == "r1"
            assert not any(isinstance(x, dict) and x["type"] == "audio.end" for x in client.frames)
            assert not any(isinstance(x, dict) and x["type"] == "session.done" for x in client.frames)
            await eventually(lambda: slot._value == 1)
            assert slot._value == 1 and session._active is None
            assert upstream.close_calls == 1
    asyncio.run(scenario())


def test_realtime_budget_is_not_reset_after_connection(tmp_path, monkeypatch):
    async def scenario():
        upstream = Upstream("silent")
        async def connect(*args, **kwargs):
            await asyncio.sleep(0.07)
            return upstream
        async with realtime(settings(tmp_path, timeout_seconds=0.1), monkeypatch, upstream, connect) as (_, client, slot):
            began = asyncio.get_running_loop().time()
            client.put(type="text.append", request_id="r1", sequence_id=0, text="Synthetic!")
            await client.event("error")
            elapsed = asyncio.get_running_loop().time() - began
            assert elapsed < 0.16
            await eventually(lambda: slot._value == 1)
            assert slot._value == 1
    asyncio.run(scenario())


def test_cancel_during_connect_and_close_hang_releases_lease(tmp_path, monkeypatch):
    async def scenario():
        entered = asyncio.Event()
        async def connect(*args, **kwargs):
            entered.set()
            await asyncio.Event().wait()
        async with realtime(settings(tmp_path), monkeypatch, Upstream(), connect) as (session, client, slot):
            client.put(type="text.append", request_id="connecting", sequence_id=0, text="Synthetic!")
            await asyncio.wait_for(entered.wait(), 1)
            request = session._active
            client.put(type="speech.cancel", request_id="connecting")
            await client.event("speech.cancelled")
            assert request.cancelled and slot._value == 1
            assert not any(isinstance(x, dict) and x["type"] == "request.accepted" for x in client.frames)

        async with realtime(settings(tmp_path), monkeypatch, Upstream("silent", hang_close=True)) as (session, client, slot):
            client.put(type="text.append", request_id="r2", sequence_id=0, text="Synthetic!")
            await client.event("request.accepted")
            client.put(type="speech.cancel", request_id="r2")
            await client.event("speech.cancelled")
            assert slot._value == 1 and session._active is None
    asyncio.run(scenario())


def test_connection_timeout_and_waiting_slot_cancel(tmp_path, monkeypatch):
    async def scenario():
        async def never_connect(*args, **kwargs):
            await asyncio.Event().wait()
        async with realtime(settings(tmp_path), monkeypatch, Upstream(), never_connect) as (_, client, slot):
            client.put(type="text.append", request_id="r1", sequence_id=0, text="Synthetic!")
            assert "timed out" in (await client.event("error"))["message"]
            await eventually(lambda: slot._value == 1)
        async with realtime(settings(tmp_path, queue_timeout_seconds=1), monkeypatch, Upstream()) as (session, client, slot):
            await slot.acquire()
            client.put(type="text.append", request_id="r2", sequence_id=0, text="Synthetic!")
            await eventually(lambda: session._active is not None)
            client.put(type="speech.cancel", request_id="r2")
            await asyncio.wait_for(client.event("speech.cancelled"), 0.3)
            assert slot._value == 0  # the lease belongs to another request
            slot.release()
    asyncio.run(scenario())


def test_late_connection_after_cancel_is_closed_without_releasing_new_slot(tmp_path, monkeypatch):
    async def scenario():
        started = asyncio.Event()
        release = asyncio.Event()
        upstream = Upstream()
        async def late_connect(*args, **kwargs):
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                await release.wait()
                return upstream
        async with realtime(settings(tmp_path), monkeypatch, upstream, late_connect) as (session, client, slot):
            client.put(type="text.append", request_id="late", sequence_id=0, text="Synthetic!")
            await started.wait()
            client.put(type="speech.cancel", request_id="late")
            await client.event("speech.cancelled")
            await slot.acquire()
            release.set()
            await eventually(lambda: upstream.closed)
            assert slot._value == 0
            assert not any(isinstance(x, dict) and x["type"] == "request.accepted" for x in client.frames)
            slot.release()
    asyncio.run(scenario())


def test_timeout_cancel_race_emits_no_success_or_duplicate_release(tmp_path, monkeypatch):
    async def scenario():
        async with realtime(settings(tmp_path), monkeypatch, Upstream("silent")) as (session, client, slot):
            client.put(type="text.append", request_id="r1", sequence_id=0, text="Synthetic!")
            await client.event("request.accepted")
            request = session._active
            await asyncio.gather(session._fail_request(request, "synthetic timeout"), session._cancel_active(reason="race", notify=True))
            await session._cleanup_request(request)
            assert slot._value == 1 and request.cancelled
            assert not any(isinstance(x, dict) and x["type"] == "audio.end" for x in client.frames)
            assert request.upstream.close_calls == 1
    asyncio.run(scenario())


def test_saturated_append_does_not_block_same_connection_cancel(tmp_path, monkeypatch):
    async def scenario():
        config = settings(tmp_path, timeout_seconds=3, queue_timeout_seconds=1)
        async with realtime(config, monkeypatch, Upstream("silent")) as (session, client, slot):
            client.put(type="text.append", request_id="full", sequence_id=0, text="x" * 2000)
            await client.event("request.accepted")
            while session._active.text_queue.qsize() != 16:
                await asyncio.sleep(0.001)
            request = session._active
            client.put(type="text.commit", request_id="full")
            client.put(type="speech.cancel", request_id="full")
            await asyncio.wait_for(client.event("playback.clear"), 0.3)
            await client.event("speech.cancelled")
            assert request.cancelled and request.text_queue.empty() and slot._value == 1
            assert not any(isinstance(x, dict) and x["type"] == "text.committed" for x in client.frames)
    asyncio.run(scenario())


def test_normal_request_disconnect_waits_for_bounded_cleanup(tmp_path, monkeypatch):
    async def scenario():
        upstream = Upstream(hang_close=True)
        async with realtime(settings(tmp_path), monkeypatch, upstream) as (session, client, slot):
            client.put(type="text.append", request_id="r1", sequence_id=0, text="Synthetic.")
            client.put(type="text.commit", request_id="r1")
            await client.event("session.done")
        assert slot._value == 1 and not session._cleanup_tasks
        assert upstream.close_calls == 1
    asyncio.run(scenario())


@pytest.mark.parametrize("remaining,tail", [(0, ""), (0, "tail"), (1, "tail")])
def test_partial_commit_timeout_aborts_request(tmp_path, remaining, tail):
    async def scenario():
        client = Downstream()
        slot = asyncio.Semaphore(1)
        await slot.acquire()
        session = make_session(client, settings(tmp_path), slot)
        session._configured = True
        request = gateway._RealtimeRequest("r1", Upstream(), asyncio.Queue(maxsize=16), slot_held=True)
        session._active = request
        request.buffered_text = tail
        for _ in range(16 - remaining):
            request.text_queue.put_nowait("queued")
        with pytest.raises(gateway._RequestStopped):
            await session._commit_text({"request_id": "r1"})
        assert not request.committed and request.cancelled
        assert request.text_queue.empty() and slot._value == 1
        assert not any(x.get("type") == "text.committed" for x in client.frames)
    asyncio.run(scenario())


def test_enqueue_operation_uses_one_deadline(tmp_path):
    async def scenario():
        session = make_session(Downstream(), settings(tmp_path, queue_timeout_seconds=0.08), asyncio.Semaphore(1))
        request = gateway._RealtimeRequest("r1", Upstream(), asyncio.Queue(maxsize=1))
        session._active = request
        request.text_queue.put_nowait("old")
        async def drain():
            await asyncio.sleep(0.05)
            request.text_queue.get_nowait()
            await asyncio.sleep(0.05)
            if not request.text_queue.empty():
                request.text_queue.get_nowait()
        drain_task = asyncio.create_task(drain())
        with pytest.raises(gateway._RequestStopped):
            await session._enqueue_text(request, ["one", "two"])
        await drain_task
        assert request.cancelled
    asyncio.run(scenario())


def test_cancel_audio_race_has_no_pcm_after_clear_and_old_cleanup_is_idempotent(tmp_path):
    async def scenario():
        client = Downstream()
        entered = asyncio.Event()
        release = asyncio.Event()
        async def slow_bytes(pcm):
            entered.set()
            await release.wait()
            client.frames.append(pcm)
        client.send_bytes = slow_bytes
        slot = asyncio.Semaphore(1)
        await slot.acquire()
        session = make_session(client, settings(tmp_path, queue_timeout_seconds=0.5), slot)
        old = gateway._RealtimeRequest("old", Upstream(), asyncio.Queue(), slot_held=True)
        session._active = old
        audio = asyncio.create_task(session._send_audio(old, b"\x00\x00"))
        old.worker = audio
        await entered.wait()
        cancel = asyncio.create_task(session._cancel_active(reason="test", notify=True))
        await asyncio.sleep(0)
        assert old.cancelled
        release.set()
        await asyncio.gather(audio, cancel)
        clear_index = next(i for i, x in enumerate(client.frames) if isinstance(x, dict) and x["type"] == "playback.clear")
        await session._send_audio(old, b"late")
        assert not any(isinstance(x, bytes) for x in client.frames[clear_index + 1:])
        await slot.acquire()
        new = gateway._RealtimeRequest("new", Upstream(), asyncio.Queue(), slot_held=True)
        session._active = new
        await session._cleanup_request(old)
        assert slot._value == 0 and session._active is new
        with pytest.raises(ValueError):
            await session._cancel_active(reason="wrong id", notify=True, expected_request_id="old")
        assert not new.cancelled
        await session._cancel_active(reason="done", notify=True)
        await session._cancel_active(reason="again", notify=True)
        assert slot._value == 1
    asyncio.run(scenario())


@pytest.mark.parametrize('invalid', [
    {'profile_id':'missing'}, {'profile_id':''}, {'audio':{'sample_rate':24000}}, {'unknown':True},
])
def test_failed_switch_cannot_speak_queued_text_and_allows_recovery(tmp_path, monkeypatch, invalid):
    async def scenario():
        upstream = Upstream()
        async with realtime(settings(tmp_path,timeout_seconds=2),monkeypatch,upstream) as (session,client,slot):
            old = session.service.voice
            def voice(actor, profile_id=None):
                if profile_id == 'missing':
                    raise gateway.AppError('missing','missing',404)
                return {**old(actor,profile_id),'ref_text':profile_id}
            session.service.voice = voice
            client.put(type='session.configure',**invalid)
            client.put(type='text.append',request_id='bad',text='不能使用旧音色。')
            client.put(type='text.commit',request_id='bad')
            await eventually(lambda: sum(isinstance(e,dict) and e['type']=='error' for e in client.frames)==3)
            assert not session._configured and session._voice is None and not upstream.sent
            assert slot._value == 1
            client.put(type='session.configure',profile_id='new')
            client.put(type='text.append',request_id='ok',text='已切换。')
            client.put(type='text.commit',request_id='ok')
            assert (await client.event('session.done'))['request_id']=='ok'
            assert upstream.sent[0]['ref_text']=='new'
    asyncio.run(scenario())


def test_switch_during_playback_aborts_and_requires_new_configuration(tmp_path, monkeypatch):
    async def scenario():
        playing, resumed = Upstream('stall_after_pcm'), Upstream()
        engines = iter([playing, resumed])
        async def connect(*args, **kwargs):
            return next(engines)
        async with realtime(settings(tmp_path, timeout_seconds=2), monkeypatch, None, connect) as (session, client, slot):
            client.put(type='text.append', request_id='first', text='正在播放。')
            await client.event('audio.chunk')
            client.put(type='session.configure', profile_id='replacement')
            assert (await client.event('playback.clear'))['request_id'] == 'first'
            await client.event('error')
            await eventually(lambda: playing.closed and slot._value == 1)
            assert not session._configured and session._voice is None and session._active is None
            client.put(type='text.append', request_id='blocked', text='必须拦截。')
            await eventually(lambda: any(isinstance(e, dict) and e['type']=='error'
                                         and e.get('request_id')=='blocked' for e in client.frames))
            assert not resumed.sent
            client.put(type='session.configure', profile_id='replacement')
            client.put(type='text.append', request_id='new', text='继续。')
            client.put(type='text.commit', request_id='new')
            assert (await client.event('session.done'))['request_id'] == 'new'
    asyncio.run(scenario())


def test_same_id_connections_cancel_only_their_own_segment(tmp_path, monkeypatch):
    async def scenario():
        a, b = Upstream('stall_after_pcm'), Upstream('stall_after_pcm')
        engines = iter([a,b])
        async def connect(*args,**kwargs):
            return next(engines)
        cfg = settings(tmp_path, timeout_seconds=2,queue_timeout_seconds=.25)
        async with (realtime(cfg,monkeypatch,None,connect) as (_,c1,_),
                    realtime(cfg,monkeypatch,None,connect) as (_,c2,_)):
            for client in (c1,c2):
                client.put(type='text.append',request_id='shared',text='测试。')
                assert (await client.event('audio.chunk'))['request_id']=='shared'
            first, second = a.sent[-1]['request_id'], b.sent[-1]['request_id']
            assert first != second
            c1.put(type='speech.cancel',request_id='shared')
            await eventually(lambda: a.sent[-1]['type']=='input.cancel')
            assert a.sent[-1]['request_id']==first
            a.responses.put_nowait(json.dumps({'type':'speech.cancelled','request_id':first,
                                               'cancellation_acknowledged':True}))
            cancelled = await c1.event('speech.cancelled')
            assert cancelled['upstream_acknowledged'] and cancelled['request_id']=='shared'
            assert not b.closed and not any(e['type']=='input.cancel' for e in b.sent)
            c2.put(type='text.commit',request_id='shared')
            b.responses.put_nowait(b'\x02\x00')
            b.responses.put_nowait(json.dumps({'type':'audio.done','utterance_index':0,'sentence_index':0,
                                               'error':False,'total_bytes':4}))
            b.responses.put_nowait(json.dumps({'type':'session.done','utterance_index':0,'total_sentences':1}))
            terminal = await c2.event('session.done')
            assert terminal['request_id']=='shared' and terminal['final_audio_sequence_id']==1
    asyncio.run(scenario())


@pytest.mark.parametrize('mode', ['split','empty','odd','flag','bytes','duplicate','no_end','wrong_id',
                                  'wrong_format','wrong_rate','wrong_utterance','failed_status',
                                  'session_error','stereo','malformed'])
def test_realtime_checks_each_pcm_terminal(tmp_path, monkeypatch, mode):
    async def scenario():
        upstream = Upstream('silent')
        async with realtime(settings(tmp_path,timeout_seconds=1),monkeypatch,upstream) as (session,client,slot):
            client.put(type='text.append',request_id='r',text='测试。')
            client.put(type='text.commit',request_id='r')
            await eventually(lambda: any(e['type']=='input.done' for e in upstream.sent))
            def put(event):
                upstream.responses.put_nowait(event if isinstance(event,bytes) else json.dumps(event))
            fields = {'utterance_index':0,'sentence_index':0}
            if mode=='malformed':
                upstream.responses.put_nowait('{')
            put({**fields,'type':'audio.start','format':'wav' if mode=='wrong_format' else 'pcm',
                 'channels':2 if mode=='stereo' else 1,
                 'sample_rate':16000 if mode=='wrong_rate' else 48000})
            put(b'' if mode=='empty' else b'\x01')
            if mode!='odd':
                put(b'\x00')
            end = {**fields,'type':'audio.done','error':mode=='flag',
                   'total_bytes':4 if mode=='bytes' else 1 if mode=='odd' else 2}
            if mode!='no_end':
                put(end)
            if mode=='duplicate':
                put(end)
            put({'type':'session.done','utterance_index':2 if mode=='wrong_utterance' else 0,
                 'error':mode=='session_error',
                 'total_sentences':1,'status':'failed' if mode=='failed_status' else 'completed',
                 'request_id':'other' if mode=='wrong_id' else None})
            if mode=='split':
                assert (await client.event('session.done'))['final_audio_sequence_id']==0
                assert [x for x in client.frames if isinstance(x,bytes)] == [b'\x01\x00']
            else:
                await client.event('error')
                assert any(isinstance(e,dict) and e['type']=='playback.clear' for e in client.frames)
                assert not any(isinstance(e,dict) and e['type']=='session.done' for e in client.frames)
            await eventually(lambda: slot._value==1 and session._active is None)
    asyncio.run(scenario())


