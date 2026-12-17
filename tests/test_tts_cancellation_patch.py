"""Source-transform tests for the pinned vLLM-Omni cancellation adapter."""

from __future__ import annotations

import ast
import asyncio
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest


PATCH_PATH = Path(__file__).parents[1] / "scripts/voxcpm2/patch_cancellation.py"


def load_patch():
    spec = importlib.util.spec_from_file_location("synthetic_cancellation_patch", PATCH_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.require_owned_environment = lambda path=None: None  # Synthetic transform target only.
    return module


def original_upstream():
    # Minimal original handler shell. The pinned upstream replacement anchor
    # is inserted verbatim; no model or installed vLLM package is loaded.
    tree = ast.parse(PATCH_PATH.read_text(encoding="utf-8"))
    generation = next(node.args[1].value for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "replace_once"
        and len(node.args) == 4 and isinstance(node.args[3], ast.Constant)
        and node.args[3].value == "interruptible input.done generation")
    return '''class Serving:
    async def handle(self, websocket):
        config = {}
        text_parts = ["Synthetic"]
        utterance_index = 0

        try:
            while True:
                msg = await self._parse_message(websocket, await websocket.receive_text())
                msg_type = msg["type"]
                if msg_type == "input.done":
                    full_text = " ".join(text_parts)
''' + generation + '''                elif msg_type == "session.close":
                    await websocket.close()
                    return
        except WebSocketDisconnect:
            logger.info("Streaming speech: client disconnected")

    async def _generate_and_send(
        self, websocket, config, text, *,
        utterance_index: int,
        sentence_index: int,
    ) -> None:
        generation_failed = False
        request_id = None
        try:
            request = {}
            if True:
                request_id, generator, _ = await self._speech_service._prepare_speech_generation(request)
            await generator
        except ValueError:
            raise
        except Exception as e:
            generation_failed = True
'''


def install_synthetic(patch, tmp_path, monkeypatch, initial=None):
    target = tmp_path / "serving_speech_stream.py"
    target.write_text(original_upstream() if initial is None else initial, encoding="utf-8")
    monkeypatch.setattr(patch.importlib.metadata, "version", lambda name: "0.26.0")
    parent = None
    for name in ("vllm_omni", "vllm_omni.entrypoints", "vllm_omni.entrypoints.openai",
                 "vllm_omni.entrypoints.openai.serving_speech_stream"):
        module = ModuleType(name)
        module.__file__ = str(target)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
        if parent is not None:
            setattr(parent, name.rsplit(".", 1)[1], module)
        parent = module
    patch.main()
    return target


def test_patch_script_contains_explicit_engine_abort_and_acknowledgement() -> None:
    source = PATCH_PATH.read_text(encoding="utf-8")
    ast.parse(source)

    assert 'engine_client.abort(generation_request_id)' in source
    assert 'engine_client.abort(request_id)' in source
    assert '"input.cancel", "session.cancel"' in source
    assert '"type": "speech.cancelled"' in source
    assert 'MARKER = "# VoiceBox explicit speech cancellation v3"' in source


@pytest.mark.parametrize("installed_version", ["fresh", "v1", "v2"])
def test_install_upgrades_old_versions_and_is_idempotent(tmp_path, monkeypatch, installed_version):
    patch = load_patch()
    target = install_synthetic(patch, tmp_path, monkeypatch)
    expected = target.read_text(encoding="utf-8")
    if installed_version != "fresh":
        marker = patch.MARKER_V1 if installed_version == "v1" else patch.MARKER_V2
        legacy = expected.replace(patch.MARKER, marker).replace(patch.COMPLETION_WAIT_V3, patch.COMPLETION_WAIT_V2)
        if installed_version == "v1":
            legacy = legacy.replace("        generation_failed = False\n        try:\n",
                "        generation_failed = False\n        request_id = None\n        try:\n")
        target.write_text(legacy, encoding="utf-8")
        patch.main()
        assert target.read_text(encoding="utf-8") == expected
    backup = target.with_suffix(".py.voicebox-original").read_bytes()
    patch.main()
    assert target.read_text(encoding="utf-8") == expected
    assert target.with_suffix(".py.voicebox-original").read_bytes() == backup
    compile(expected, str(target), "exec")


@pytest.mark.parametrize("control", ["input.cancel", "session.cancel", "session.close"])
@pytest.mark.parametrize("schedule", ["both_done", "receive_done_after_wait", "generation_pending"])
def test_received_cancel_wins_over_generation_completion(tmp_path, monkeypatch, control, schedule):
    patch = load_patch()
    target = install_synthetic(patch, tmp_path, monkeypatch)

    async def scenario():
        events, aborted, wait_results, generated = [], [], [], []

        class Disconnected(Exception):
            pass

        class Socket:
            calls = 0
            closed = False
            async def receive_text(self):
                self.calls += 1
                if self.calls == 1:
                    return json.dumps({"type": "input.done", "request_id": "synthetic"})
                if self.calls == 2:
                    return json.dumps({"type": control, "request_id": "synthetic"})
                raise Disconnected()
            async def send_json(self, value):
                events.append(value)
            async def close(self):
                self.closed = True

        async def generate(*args, **kwargs):
            generated.append(True)
            if schedule == "generation_pending":
                await asyncio.Event().wait()

        async def abort(request_id):
            aborted.append(request_id)

        async def parse(websocket, raw):
            return json.loads(raw)

        async def wait(tasks, **kwargs):
            done, pending = await asyncio.wait(tasks, **kwargs)
            wait_results.append(len(done))
            if schedule == "receive_done_after_wait":
                # Model a receiver finishing just after wait took its snapshot.
                return {task for task in done if task.get_coro().__name__ == "generate"}, set()
            return done, pending

        namespace = {"asyncio": SimpleNamespace(create_task=asyncio.create_task, wait=wait,
            FIRST_COMPLETED=asyncio.FIRST_COMPLETED, CancelledError=asyncio.CancelledError),
            "WebSocketDisconnect": Disconnected, "logger": SimpleNamespace(info=lambda *args: None)}
        exec(compile(target.read_text(encoding="utf-8"), str(target), "exec"), namespace)
        handler = namespace["Serving"]()
        handler._generate_and_send = generate
        handler._parse_message = parse
        handler._speech_service = SimpleNamespace(engine_client=SimpleNamespace(abort=abort))
        socket = Socket()
        await asyncio.wait_for(handler.handle(socket), 1)
        assert generated == [True]
        assert wait_results == ([1] if schedule == "generation_pending" else [2])
        assert aborted == ["synthetic"]
        assert [event["type"] for event in events] == ["speech.cancelled"]
        assert events[0]["cancellation_acknowledged"] is True
        assert socket.closed is (control == "session.close")

    asyncio.run(scenario())


def test_generation_completion_cancels_only_an_unconsumed_receive(tmp_path, monkeypatch):
    patch = load_patch()
    target = install_synthetic(patch, tmp_path, monkeypatch)

    async def scenario():
        events, receive_cancelled = [], []

        class Disconnected(Exception):
            pass

        class Socket:
            calls = 0
            async def receive_text(self):
                self.calls += 1
                if self.calls == 1:
                    return json.dumps({"type": "input.done", "request_id": "synthetic"})
                if self.calls == 2:
                    try:
                        await asyncio.Event().wait()
                    except asyncio.CancelledError:
                        receive_cancelled.append(True)
                        raise
                raise Disconnected()
            async def send_json(self, value):
                events.append(value)

        async def generate(*args, **kwargs):
            pass
        async def parse(websocket, raw):
            return json.loads(raw)

        namespace = {"asyncio": asyncio, "WebSocketDisconnect": Disconnected,
            "logger": SimpleNamespace(info=lambda *args: None)}
        exec(compile(target.read_text(encoding="utf-8"), str(target), "exec"), namespace)
        handler = namespace["Serving"]()
        handler._generate_and_send = generate
        handler._parse_message = parse
        await asyncio.wait_for(handler.handle(Socket()), 1)
        assert receive_cancelled == [True]
        assert [event["type"] for event in events] == ["session.done"]

    asyncio.run(scenario())
