"""Patch vLLM-Omni 0.26's speech WebSocket with explicit cancellation.

The upstream 0.26 handler blocks inside ``input.done`` and only aborts the
engine after a WebSocket disconnect. VoiceBox's realtime gateway needs
``input.cancel`` / ``session.cancel`` acknowledgement without tearing down the
whole robot session, so the setup script applies this idempotent source patch.
"""

from __future__ import annotations

import importlib.metadata
import sys
from pathlib import Path


SUPPORTED_VERSION = "0.26.0"
MARKER_V1 = "# VoiceBox explicit speech cancellation v1"
MARKER_V2 = "# VoiceBox explicit speech cancellation v2"
MARKER = "# VoiceBox explicit speech cancellation v3"

# Kept verbatim so existing v1/v2 installations can be upgraded, too.
COMPLETION_WAIT_V2 = '''                            if generation_task in done:
                                receive_task.cancel()
                                try:
                                    await receive_task
                                except asyncio.CancelledError:
                                    pass
                                await generation_task
                                generation_task = None
                                generation_request_id = None
                                total_sentences = 1
                                break

                            control = await self._parse_message(websocket, receive_task.result())
                            if control is None:
                                continue
                            control_type = control.get("type")
                            if control_type in {"input.cancel", "session.cancel"}:
                                await _cancel_generation(control)
                                generation_cancelled = True
                            elif control_type == "session.close":
                                await _cancel_generation(control)
                                await websocket.close()
                                return
                            else:
                                await self._send_error(
                                    websocket,
                                    f"Only cancellation is accepted while speech is generating; got: {control_type}",
                                )
'''
COMPLETION_WAIT_V3 = '''                            # A received control message wins over simultaneous completion.
                            # Cancellation of an already-finished receive does not undo
                            # its consumed message, so always inspect its actual result.
                            if receive_task not in done:
                                receive_task.cancel()
                            try:
                                raw_control = await receive_task
                            except asyncio.CancelledError:
                                raw_control = None
                            if raw_control is not None:
                                control = await self._parse_message(websocket, raw_control)
                                control_type = control.get("type") if control is not None else None
                                if control_type in {"input.cancel", "session.cancel"}:
                                    await _cancel_generation(control)
                                    generation_cancelled = True
                                elif control_type == "session.close":
                                    await _cancel_generation(control)
                                    await websocket.close()
                                    return
                                elif control is not None:
                                    await self._send_error(
                                        websocket,
                                        f"Only cancellation is accepted while speech is generating; got: {control_type}",
                                    )
                            if generation_task is not None and generation_task in done:
                                await generation_task
                                generation_task = None
                                generation_request_id = None
                                total_sentences = 1
                                break
'''


def replace_once(source: str, old: str, new: str, description: str) -> str:
    count = source.count(old)
    if count != 1:
        raise RuntimeError(f"Cannot patch {description}: expected one match, found {count}")
    return source.replace(old, new, 1)


def require_owned_environment(path=None):
    expected = Path.home() / '.local/share/voxcpm2-lab/venv'
    if any(item.is_symlink() for item in [expected, *expected.parents] if item != Path.home().parent):
        raise RuntimeError('Inference environment must not redirect to another environment')
    owned = expected.resolve()
    if Path(sys.prefix).resolve() != owned or (path is not None and not path.is_relative_to(owned)):
        raise RuntimeError('Patch is restricted to the dedicated VoxCPM2 Lab inference environment')


def main() -> None:
    require_owned_environment()
    version = importlib.metadata.version("vllm-omni")
    if version != SUPPORTED_VERSION:
        raise RuntimeError(
            f"Cancellation patch supports vllm-omni {SUPPORTED_VERSION}, found {version}. "
            "Review upstream serving_speech_stream.py before updating the pin."
        )

    import vllm_omni.entrypoints.openai.serving_speech_stream as speech_stream

    path = Path(speech_stream.__file__).resolve()
    require_owned_environment(path)
    source = path.read_text(encoding="utf-8")
    if MARKER in source:
        print(f"VoxCPM cancellation patch already installed: {path}")
        return
    previous_marker = MARKER_V1 if MARKER_V1 in source else MARKER_V2 if MARKER_V2 in source else None
    if previous_marker is not None:
        source = replace_once(source, previous_marker, MARKER, "patch version marker")
        if previous_marker == MARKER_V1:
            source = replace_once(
                source,
                "        generation_failed = False\n        request_id = None\n        try:\n",
                "        generation_failed = False\n        try:\n",
                "stable engine request id upgrade",
            )
        source = replace_once(source, COMPLETION_WAIT_V2, COMPLETION_WAIT_V3, "completion/cancel race upgrade")
        compile(source, str(path), "exec")
        backup = path.with_suffix(path.suffix + ".voicebox-original")
        if not backup.exists():
            backup.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
        path.write_text(source, encoding="utf-8")
        print(f"Upgraded VoxCPM cancellation patch: {path}")
        return

    source = replace_once(
        source,
        "        utterance_index = 0\n\n        try:\n",
        """        utterance_index = 0
        generation_task: asyncio.Task | None = None
        generation_request_id: str | None = None

        # VoiceBox explicit speech cancellation v3
        async def _cancel_generation(msg: dict) -> None:
            nonlocal generation_task, generation_request_id
            request_id = str(msg.get("request_id") or generation_request_id or "")
            if generation_request_id is not None:
                await self._speech_service.engine_client.abort(generation_request_id)
            if generation_task is not None and not generation_task.done():
                generation_task.cancel()
                try:
                    await generation_task
                except asyncio.CancelledError:
                    pass
            generation_task = None
            generation_request_id = None
            text_parts.clear()
            await websocket.send_json(
                {
                    "type": "speech.cancelled",
                    "request_id": request_id or None,
                    "cancellation_acknowledged": True,
                }
            )

        try:
""",
        "session cancellation state",
    )
    source = replace_once(
        source,
        """                    total_sentences = 0
                    if full_text:
                        # However long the buffered text is, the pipeline takes
                        # it as one request, so every flush is sentence 0 of 1.
                        await self._generate_and_send(
                            websocket,
                            config,
                            full_text,
                            utterance_index=utterance_index,
                            sentence_index=0,
                        )
                        total_sentences = 1

                    await websocket.send_json(
                        {
                            "type": "session.done",
                            "utterance_index": utterance_index,
                            "total_sentences": total_sentences,
                        }
                    )
                    utterance_index += 1
""",
        """                    total_sentences = 0
                    generation_cancelled = False
                    if full_text:
                        generation_request_id = str(msg.get("request_id") or "") or None
                        generation_task = asyncio.create_task(
                            self._generate_and_send(
                                websocket,
                                config,
                                full_text,
                                utterance_index=utterance_index,
                                sentence_index=0,
                                request_id=generation_request_id,
                            )
                        )
                        while generation_task is not None:
                            receive_task = asyncio.create_task(websocket.receive_text())
                            done, _ = await asyncio.wait(
                                {generation_task, receive_task},
                                return_when=asyncio.FIRST_COMPLETED,
                            )
                            if generation_task in done:
                                receive_task.cancel()
                                try:
                                    await receive_task
                                except asyncio.CancelledError:
                                    pass
                                await generation_task
                                generation_task = None
                                generation_request_id = None
                                total_sentences = 1
                                break

                            control = await self._parse_message(websocket, receive_task.result())
                            if control is None:
                                continue
                            control_type = control.get("type")
                            if control_type in {"input.cancel", "session.cancel"}:
                                await _cancel_generation(control)
                                generation_cancelled = True
                            elif control_type == "session.close":
                                await _cancel_generation(control)
                                await websocket.close()
                                return
                            else:
                                await self._send_error(
                                    websocket,
                                    f"Only cancellation is accepted while speech is generating; got: {control_type}",
                                )

                    if not generation_cancelled:
                        await websocket.send_json(
                            {
                                "type": "session.done",
                                "utterance_index": utterance_index,
                                "total_sentences": total_sentences,
                            }
                        )
                    utterance_index += 1
""",
        "interruptible input.done generation",
    )
    source = replace_once(
        source,
        """                elif msg_type == "session.close":
                    await websocket.close()
                    return
""",
        """                elif msg_type in {"input.cancel", "session.cancel"}:
                    await _cancel_generation(msg)

                elif msg_type == "session.close":
                    await _cancel_generation(msg)
                    await websocket.close()
                    return
""",
        "top-level cancel messages",
    )
    source = replace_once(
        source,
        "        except WebSocketDisconnect:\n            logger.info(\"Streaming speech: client disconnected\")\n",
        """        except WebSocketDisconnect:
            logger.info("Streaming speech: client disconnected")
            if generation_request_id is not None:
                await self._speech_service.engine_client.abort(generation_request_id)
""",
        "disconnect abort",
    )
    source = replace_once(
        source,
        """        utterance_index: int,
        sentence_index: int,
    ) -> None:
""",
        """        utterance_index: int,
        sentence_index: int,
        request_id: str | None = None,
    ) -> None:
""",
        "request id parameter",
    )
    source = replace_once(
        source,
        "                request_id, generator, _ = await self._speech_service._prepare_speech_generation(request)\n",
        """                request_id, generator, _ = await self._speech_service._prepare_speech_generation(
                    request,
                    request_id=request_id,
                )
""",
        "stable engine request id",
    )
    source = replace_once(
        source,
        "        generation_failed = False\n        request_id = None\n        try:\n",
        "        generation_failed = False\n        try:\n",
        "preserve stable engine request id",
    )
    source = replace_once(
        source,
        """            raise
        except Exception as e:
            generation_failed = True
""",
        """            raise
        except asyncio.CancelledError:
            if request_id is not None:
                await self._speech_service.engine_client.abort(request_id)
            raise
        except Exception as e:
            generation_failed = True
""",
        "task cancellation abort",
    )

    source = replace_once(source, COMPLETION_WAIT_V2, COMPLETION_WAIT_V3, "completion/cancel race")
    compile(source, str(path), "exec")
    backup = path.with_suffix(path.suffix + ".voicebox-original")
    if not backup.exists():
        backup.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    path.write_text(source, encoding="utf-8")
    print(f"Installed VoxCPM cancellation patch: {path}")


if __name__ == "__main__":
    main()
