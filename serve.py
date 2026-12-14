"""Asynchronous WebSocket server for the PLE Agent Harness.

Requirements satisfied:
- Binds to `0.0.0.0:$PORT` (startup < 120s; typically < 1s).
- Handles up to 8 concurrent tasks via `asyncio.Semaphore`.
- Parses and emits UTF-8 JSON frames with base64 file payload support.
- Defensive error handling for malformed UTF-8/JSON, invalid base64, timeouts,
  and unhandled exceptions so every task terminates cleanly with `done` or `error`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import signal
import sys
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import websockets
from websockets.asyncio.server import ServerConnection, serve

from harness import (
    EnvironmentBackend,
    HarnessConfig,
    HarnessResult,
    InputFilePayload,
    LocalWorkspaceBackend,
    PLEAgentHarness,
    TaskRequest,
    WebSocketToolBackend,
    load_harness_config,
)
from telemetry import ResourceHomeostasisMonitor, get_container_resource_profile

logging.basicConfig(
    level=os.environ.get("PLE_LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("ple.serve")


# ------------------------------------------------------------------------------
# PLE WebSocket Protocol Adapter (UTF-8 JSON + Base64)
# ------------------------------------------------------------------------------


@dataclass(slots=True)
class IncomingFrame:
    msg_type: str
    raw: dict[str, Any]


class PLEProtocolAdapter:
    """Translates between wire JSON frames and normalized `TaskRequest` / `done` frames.

    Adjust field aliases here if the official `google-research/ple` evaluator
    changes frame key names, without touching `harness.py` or `verifiers.py`.
    """

    @staticmethod
    def parse_frame(payload: str | bytes) -> IncomingFrame:
        if isinstance(payload, bytes):
            try:
                text = payload.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError(f"Frame is not valid UTF-8: {exc}") from exc
        else:
            text = payload

        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON frame: {exc}") from exc

        if not isinstance(data, dict):
            raise ValueError("JSON frame root must be an object.")

        msg_type = str(data.get("type") or data.get("event") or "task").lower()
        return IncomingFrame(msg_type=msg_type, raw=data)

    @staticmethod
    def to_task_request(frame: dict[str, Any]) -> TaskRequest:
        task_id = str(frame.get("task_id") or frame.get("id") or f"task_{uuid.uuid4().hex[:8]}")
        prompt = str(
            frame.get("prompt")
            or frame.get("instruction")
            or frame.get("problem")
            or frame.get("query")
            or ""
        ).strip()
        if not prompt:
            raise ValueError("Task frame missing non-empty `prompt` / `instruction`.")

        raw_files = frame.get("files") or frame.get("input_files") or []
        input_files: list[InputFilePayload] = []
        if isinstance(raw_files, list):
            for entry in raw_files:
                if isinstance(entry, dict) and "path" in entry:
                    b64 = entry.get("content_b64") or entry.get("content") or ""
                    input_files.append(InputFilePayload(path=str(entry["path"]), content_b64=str(b64)))
        elif isinstance(raw_files, dict):
            for path_key, b64_val in raw_files.items():
                input_files.append(InputFilePayload(path=str(path_key), content_b64=str(b64_val)))

        deliverables = frame.get("expected_deliverables") or frame.get("deliverables") or []
        if not isinstance(deliverables, list):
            deliverables = [str(deliverables)]

        timeout_raw = frame.get("timeout_sec") or frame.get("timeout")
        timeout_sec = int(timeout_raw) if timeout_raw is not None else None

        return TaskRequest(
            task_id=task_id,
            prompt=prompt,
            workspace_dir=frame.get("workspace_dir") or frame.get("workdir"),
            expected_deliverables=[str(p) for p in deliverables],
            input_files=input_files,
            timeout_sec=timeout_sec,
            model_api=frame.get("model_api"),
            model_api_base=frame.get("model_api_base"),
            ablation_overrides=dict(frame.get("ablation_overrides") or {}),
            mcp_servers=list(frame.get("mcp_servers") or []),
            metadata=dict(frame.get("metadata") or {}),
        )

    @staticmethod
    def build_done_frame(result: HarnessResult) -> str:
        payload = {
            "type": "done",
            "task_id": result.task_id,
            "run_id": result.run_id,
            "status": result.status,
            "summary": result.summary,
            "verification": result.verification_report.to_dict(),
            "deliverables": result.deliverables,
            "telemetry": result.telemetry.to_dict(),
            "error_category": result.error_category,
            "error_message": result.error_message,
        }
        return json.dumps(payload, ensure_ascii=False)

    @staticmethod
    def build_error_frame(
        *,
        task_id: str | None,
        code: str,
        message: str,
    ) -> str:
        return json.dumps(
            {
                "type": "error",
                "task_id": task_id,
                "error": {"code": code, "message": message},
            },
            ensure_ascii=False,
        )


# ------------------------------------------------------------------------------
# WebSocket Server & Concurrency Manager
# ------------------------------------------------------------------------------


class PLEWebSocketServer:
    """Concurrent WebSocket server supporting up to 8 simultaneous PLE tasks."""

    def __init__(self, config: HarnessConfig, *, run_id: str | None = None) -> None:
        self.config = config
        self.run_id = run_id or f"run_{uuid.uuid4().hex[:10]}"
        self.semaphore = asyncio.Semaphore(config.server.max_concurrent_tasks)
        self.homeostasis = ResourceHomeostasisMonitor()
        self._active_tasks: set[asyncio.Task[Any]] = set()
        self._send_locks: dict[int, asyncio.Lock] = {}

    async def _safe_send(self, ws: ServerConnection, text: str) -> None:
        key = id(ws)
        lock = self._send_locks.setdefault(key, asyncio.Lock())
        async with lock:
            await ws.send(text)

    async def handle_connection(self, ws: ServerConnection) -> None:
        remote = ws.remote_address
        logger.info("WebSocket client connected: %s", remote)
        pending_rpc: dict[str, asyncio.Future[dict[str, Any]]] = {}

        async def rpc_sender(op: str, params: dict[str, Any], *, timeout: int = 120) -> dict[str, Any]:
            req_id = f"rpc_{uuid.uuid4().hex[:10]}"
            fut: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
            pending_rpc[req_id] = fut
            frame = json.dumps(
                {"type": "tool_request", "request_id": req_id, "op": op, "params": params},
                ensure_ascii=False,
            )
            await self._safe_send(ws, frame)
            try:
                return await asyncio.wait_for(fut, timeout=timeout)
            finally:
                pending_rpc.pop(req_id, None)

        try:
            async for raw_message in ws:
                try:
                    frame = PLEProtocolAdapter.parse_frame(raw_message)
                except ValueError as exc:
                    await self._safe_send(
                        ws,
                        PLEProtocolAdapter.build_error_frame(
                            task_id=None, code="invalid_frame", message=str(exc)
                        ),
                    )
                    continue

                if frame.msg_type == "ping":
                    await self._safe_send(ws, json.dumps({"type": "pong"}))
                    continue

                if frame.msg_type in ("tool_response", "rpc_response"):
                    req_id = str(frame.raw.get("request_id") or "")
                    fut = pending_rpc.get(req_id)
                    if fut and not fut.done():
                        if err := frame.raw.get("error"):
                            fut.set_exception(RuntimeError(str(err)))
                        else:
                            fut.set_result(dict(frame.raw.get("result") or frame.raw))
                    continue

                if frame.msg_type in ("task", "start", "run_task"):
                    if self.semaphore.locked() and not self.config.server.queue_excess_tasks:
                        task_id_hint = frame.raw.get("task_id")
                        await self._safe_send(
                            ws,
                            PLEProtocolAdapter.build_error_frame(
                                task_id=str(task_id_hint) if task_id_hint else None,
                                code="capacity_exceeded",
                                message=(
                                    f"Server busy: max {self.config.server.max_concurrent_tasks} "
                                    "concurrent tasks active."
                                ),
                            ),
                        )
                        continue

                    try:
                        req = PLEProtocolAdapter.to_task_request(frame.raw)
                    except ValueError as exc:
                        await self._safe_send(
                            ws,
                            PLEProtocolAdapter.build_error_frame(
                                task_id=str(frame.raw.get("task_id")) if frame.raw.get("task_id") else None,
                                code="invalid_task_request",
                                message=str(exc),
                            ),
                        )
                        continue

                    use_remote_rpc = bool(frame.raw.get("remote_tool_proxy", False))
                    task = asyncio.create_task(
                        self._run_task_with_guard(ws, req, use_remote_rpc, rpc_sender)
                    )
                    self._active_tasks.add(task)
                    task.add_done_callback(self._active_tasks.discard)
                    continue

                await self._safe_send(
                    ws,
                    PLEProtocolAdapter.build_error_frame(
                        task_id=None,
                        code="unsupported_message_type",
                        message=f"Unsupported message type: {frame.msg_type}",
                    ),
                )

        except websockets.ConnectionClosed:
            logger.info("WebSocket client disconnected: %s", remote)
        finally:
            for fut in pending_rpc.values():
                if not fut.done():
                    fut.cancel()
            self._send_locks.pop(id(ws), None)

    async def _run_task_with_guard(
        self,
        ws: ServerConnection,
        request: TaskRequest,
        use_remote_rpc: bool,
        rpc_sender: Any,
    ) -> None:
        async with self.semaphore:
            logger.info("Starting task_id=%s (run_id=%s)", request.task_id, self.run_id)
            harness = PLEAgentHarness(self.config, run_id=self.run_id)
            scratch_ctx: tempfile.TemporaryDirectory[str] | None = None

            try:
                backend: EnvironmentBackend
                if use_remote_rpc:
                    scratch_ctx = tempfile.TemporaryDirectory(prefix=f"ple_{request.task_id}_")
                    backend = WebSocketToolBackend(
                        local_scratch_dir=Path(scratch_ctx.name),
                        rpc_sender=rpc_sender,
                        rpc_timeout_sec=self.config.agent.command_timeout_sec,
                    )
                else:
                    if request.workspace_dir:
                        ws_path = Path(request.workspace_dir)
                    else:
                        scratch_ctx = tempfile.TemporaryDirectory(prefix=f"ple_{request.task_id}_")
                        ws_path = Path(scratch_ctx.name)
                    backend = LocalWorkspaceBackend(
                        ws_path,
                        max_output_chars=self.config.agent.max_command_output_chars,
                        allow_external_network=self.config.agent.allow_external_network,
                    )

                hard_limit = request.timeout_sec or self.config.agent.task_timeout_sec
                result = await asyncio.wait_for(
                    harness.run_task(request, backend),
                    timeout=hard_limit,
                )
                await self._safe_send(ws, PLEProtocolAdapter.build_done_frame(result))
                homeo = self.homeostasis.update(result.telemetry.wall_time_sec)
                logger.info(
                    "Finished task_id=%s status=%s verification=%s regime=%s term_u=%.3f pacing=%s cost=$%.4f",
                    result.task_id,
                    result.status,
                    result.verification_report.overall_status.value,
                    result.telemetry.observer_regime,
                    homeo["term_u"],
                    homeo["pacing_mode"],
                    result.telemetry.estimated_cost_usd,
                )
            except TimeoutError:
                await self._safe_send(
                    ws,
                    PLEProtocolAdapter.build_error_frame(
                        task_id=request.task_id,
                        code="task_hard_timeout",
                        message="Task exceeded hard WebSocket execution timeout.",
                    ),
                )
            except websockets.ConnectionClosed:
                logger.warning("Connection closed before sending `done` for task_id=%s", request.task_id)
            except Exception as exc:
                logger.exception("Unhandled error for task_id=%s", request.task_id)
                try:
                    await self._safe_send(
                        ws,
                        PLEProtocolAdapter.build_error_frame(
                            task_id=request.task_id,
                            code="internal_harness_error",
                            message=f"{type(exc).__name__}: {exc}",
                        ),
                    )
                except websockets.ConnectionClosed:
                    pass
            finally:
                if scratch_ctx is not None:
                    scratch_ctx.cleanup()


async def run_server(config: HarnessConfig, *, run_id: str | None = None) -> None:
    profile = get_container_resource_profile()
    effective_max_msg = min(
        config.server.max_message_bytes,
        int(profile.get("recommended_max_message_bytes") or config.server.max_message_bytes),
    )
    server_app = PLEWebSocketServer(config, run_id=run_id)
    stop_event = asyncio.Event()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    async with serve(
        server_app.handle_connection,
        config.server.host,
        config.server.port,
        max_size=effective_max_msg,
        ping_interval=30,
        ping_timeout=30,
    ):
        logger.info(
            "PLE Agent Harness listening on ws://%s:%d (max_concurrent=%d, model=%s, ablation=%s, cpus=%s, avail_mb=%s)",
            config.server.host,
            config.server.port,
            config.server.max_concurrent_tasks,
            config.model.model_api,
            config.submission.ablation_tag,
            profile.get("effective_cpus"),
            profile.get("available_memory_mb"),
        )
        await stop_event.wait()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PLE Agent Harness WebSocket Server")
    parser.add_argument("--config", type=Path, default=None, help="Path to submission.yaml")
    parser.add_argument("--host", type=str, default=None, help="Override bind host")
    parser.add_argument("--port", type=int, default=None, help="Override bind port")
    parser.add_argument("--run-id", type=str, default=None, help="Experiment run_id for telemetry")
    args = parser.parse_args(argv)

    cfg = load_harness_config(args.config)
    if args.host:
        cfg.server.host = args.host
    if args.port:
        cfg.server.port = args.port

    try:
        asyncio.run(run_server(cfg, run_id=args.run_id))
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
