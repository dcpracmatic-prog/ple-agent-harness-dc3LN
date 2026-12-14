"""Official PLE WebSocket server entrypoint backed by `taskbridge.py`.

Speaks the `google-research/ple` WebSocket protocol (version 1):
- Listens on `0.0.0.0:$PORT` via `taskbridge.run(solve)` (`max_size=16 MiB`,
  `ping_interval=None`).
- Runs tools inside the isolated task container via `TaskBridgeBackend`
  (`exec`, `read_file`, `write_file`, `http` for MCP).
- Connects to all `session.mcp_servers` using `taskbridge.MCPClient`
  (Streamable HTTP) and registers either direct `<server>__<tool>` functions or
  `mcp_find` + `mcp_call` when the tool catalog exceeds `DIRECT_MCP_CHARS`.
- Streams progress via `session.log` and `session.usage`, handles `cancel`,
  and returns `final_message` so `taskbridge` emits `{"type": "done", "final_message": ...}`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any

import taskbridge
from harness import (
    AGENT_TOOL_DECLARATIONS,
    DIRECT_MCP_CHARS,
    MAX_TOOLS,
    MCP_CATALOG_TOOLS,
    HarnessConfig,
    PLEAgentHarness,
    TaskBridgeBackend,
    TaskRequest,
    load_harness_config,
)

TOOL_RESULT_CHARS = 30_000
_CONFIG_PATH: Path | None = None
_RUN_ID: str | None = None


def _unique_name(name: str, taken: dict[str, Any]) -> str:
    candidate, n = name[:64], 1
    while candidate in taken:
        n += 1
        candidate = f"{name[:63 - len(str(n))]}_{n}"
    return candidate


class MCPServerWrapper(taskbridge.MCPClient):
    """Streamable-HTTP MCP client wrapper for a task container MCP server."""

    def __init__(self, session: taskbridge.Session, spec: dict[str, Any]) -> None:
        super().__init__(session, str(spec["url"]), client="ple-evidence-harness")
        self.name = str(spec.get("name") or "mcp")
        self.tools: list[dict[str, Any]] = []

    async def start(self) -> None:
        await self.initialize()
        self.tools = await self.list_tools()

    async def call(self, name: str, arguments: dict[str, Any]) -> str:
        result = await self.call_tool(name, arguments)
        parts: list[str] = []
        content = result.get("content") if isinstance(result.get("content"), list) else []
        for item in content:
            kind = item.get("type") if isinstance(item, dict) else None
            if kind == "text":
                parts.append(str(item.get("text", "")))
            elif kind == "resource":
                parts.append(json.dumps(item.get("resource"))[:TOOL_RESULT_CHARS])
            elif kind == "resource_link":
                parts.append(json.dumps(item)[:TOOL_RESULT_CHARS])
            else:
                parts.append(f"[{kind or 'unknown'} content not shown]")
        if not parts and result.get("structuredContent") is not None:
            parts.append(json.dumps(result["structuredContent"]))
        text = "\n".join(parts) or "(no content)"
        return f"error: {text}" if result.get("isError") else text


class MCPRegistry:
    """Discovers and dispatches all MCP tools attached to a PLE task session."""

    def __init__(self, session: taskbridge.Session) -> None:
        self.session = session
        self.registry: dict[str, tuple[MCPServerWrapper, dict[str, Any]]] = {}

    async def connect(self) -> tuple[list[dict[str, Any]], str]:
        for spec in self.session.mcp_servers:
            server = MCPServerWrapper(self.session, spec)
            try:
                await server.start()
            except (taskbridge.TaskError, taskbridge.MCPError, RuntimeError, ValueError) as exc:
                await self.session.log(f"MCP server {server.name} unavailable: {exc}")
                continue
            for t in server.tools:
                raw_name = re.sub(r"[^A-Za-z0-9_-]", "_", f"{server.name}__{t['name']}")
                self.registry[_unique_name(raw_name, self.registry)] = (server, t)
            await self.session.log(f"MCP server {server.name}: {len(server.tools)} tools")

        if not self.registry:
            return [], ""

        direct_defs = [
            {
                "name": name,
                "description": (t.get("description") or t["name"])[:1024],
                "parameters": (
                    {k: v for k, v in (t.get("inputSchema") or {}).items() if k != "$schema"}
                    or {"type": "object", "properties": {}}
                ),
            }
            for name, (_, t) in self.registry.items()
        ]
        if (
            len(json.dumps(direct_defs)) <= DIRECT_MCP_CHARS
            and len(AGENT_TOOL_DECLARATIONS) + len(direct_defs) <= MAX_TOOLS
        ):
            return direct_defs, (
                "MCP TOOLS: Task application tools are exposed directly as `<server>__<tool>`."
            )

        by_server: dict[str, list[str]] = {}
        for name, (server, _) in self.registry.items():
            by_server.setdefault(server.name, []).append(name)
        catalog = "\n".join(f"- {s}: {', '.join(names)}" for s, names in by_server.items())
        return list(MCP_CATALOG_TOOLS), (
            "MCP TOOLS: Call `mcp_find` to inspect parameters of any tool below, then `mcp_call`:\n"
            + catalog
        )

    def find_mcp(self, query: str) -> str:
        words = [w for w in re.split(r"[^a-z0-9]+", query.lower()) if w]

        def score(item: tuple[str, tuple[MCPServerWrapper, dict[str, Any]]]) -> int:
            name, (_, t) = item
            text = f"{name} {t.get('description') or ''}".lower()
            return (
                (query == name) * 100
                + sum(w in name.lower() for w in words) * 3
                + sum(w in text for w in words)
            )

        best = [
            item
            for item in sorted(self.registry.items(), key=score, reverse=True)[:8]
            if score(item) > 0
        ]
        if not best:
            return f"no tool matches {query!r}"
        found = [
            f"{name}: {(t.get('description') or '')[:400]}\nparameters: "
            f"{json.dumps(t.get('inputSchema') or {})}"
            for name, (_, t) in best
        ]
        while len(found) > 1 and len("\n\n".join(found)) > TOOL_RESULT_CHARS:
            found.pop()
        return "\n\n".join(found)

    async def call_mcp(self, name: str, arguments: dict[str, Any]) -> str:
        entry = self.registry.get(name)
        if entry is None:
            return f"error: unknown MCP tool {name!r}"
        server, spec = entry
        try:
            return await server.call(spec["name"], arguments)
        except (taskbridge.TaskError, taskbridge.MCPError, RuntimeError, ValueError) as exc:
            return f"error: {exc}"


async def solve(session: taskbridge.Session) -> str:
    """Execute one PLE task session over official `taskbridge.Session`."""
    cfg: HarnessConfig = load_harness_config(_CONFIG_PATH)
    run_id = _RUN_ID or f"run_{uuid.uuid4().hex[:10]}"
    task_id = str(session.task.get("session") or f"task_{uuid.uuid4().hex[:8]}")

    print(
        f"task: session={task_id} workdir={session.workdir} "
        f"model={cfg.model.model_name} mcp={len(session.mcp_servers)}",
        file=sys.stderr,
        flush=True,
    )

    mcp_registry = MCPRegistry(session)
    mcp_tools, mcp_note = await mcp_registry.connect()

    budget_raw = session.limits.get("agent_timeout_sec")
    timeout_sec = int(budget_raw) if isinstance(budget_raw, (int, float)) and budget_raw > 0 else None

    request = TaskRequest(
        task_id=task_id,
        prompt=session.instruction,
        workspace_dir=session.workdir,
        timeout_sec=timeout_sec,
        model_api=cfg.model.model_api,
        mcp_servers=list(session.mcp_servers),
        metadata={"protocol": session.task.get("protocol"), "limits": session.limits},
    )

    def update_session_summary(text: str) -> None:
        if text:
            session.final_message = text

    harness = PLEAgentHarness(cfg, run_id=run_id)
    with tempfile.TemporaryDirectory(prefix=f"ple_{task_id[:16]}_") as scratch_dir:
        backend = TaskBridgeBackend(session, local_scratch_dir=Path(scratch_dir))
        result = await harness.run_task(
            request,
            backend,
            mcp_tools=mcp_tools,
            mcp_caller=mcp_registry.call_mcp if mcp_registry.registry else None,
            mcp_finder=mcp_registry.find_mcp if mcp_registry.registry else None,
            mcp_prompt_note=mcp_note,
            on_log=session.log,
            on_usage=session.usage,
            on_progress_summary=update_session_summary,
            cancel_event=session.cancelled,
        )

    session.final_message = result.summary
    return result.summary


def main(argv: list[str] | None = None) -> int:
    global _CONFIG_PATH, _RUN_ID
    parser = argparse.ArgumentParser(description="PLE Agent Harness WebSocket Server")
    parser.add_argument("--config", type=Path, default=None, help="Path to submission.yaml")
    parser.add_argument("--port", type=int, default=None, help="Override bind port")
    parser.add_argument("--run-id", type=str, default=None, help="Telemetry run_id")
    args = parser.parse_args(argv)

    _CONFIG_PATH = args.config
    _RUN_ID = args.run_id
    port = args.port or int(os.environ.get("PORT", 8080))
    taskbridge.run(solve, port=port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
