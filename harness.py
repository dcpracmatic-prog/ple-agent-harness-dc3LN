"""Core orchestrator for the PLE Agent Harness.

Compliant with the official `google-research/ple` WebSocket v1 protocol
(`taskbridge.py`) and sponsored model gateway (`docs/models.md`):
1. Configuration loaded cleanly from flat `submission.yaml` + `env:` / runtime
   environment variables (`MODEL_API`, `MODEL_NAME`, `MODEL_BASE_URL`,
   `MODEL_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `PLE_*`).
2. `EnvironmentBackend` abstraction supporting both `TaskBridgeBackend`
   (official `exec` / `read_file` / `write_file` / `http` MCP execution inside
   the isolated task container) and `LocalWorkspaceBackend` (for unit tests).
3. Streaming OpenAI-compatible client (`openai.AsyncOpenAI`) with generous
   timeouts (900-1800s), `max_tokens=32000`, `MODEL_NAME` bare ID, automatic
   context compaction, Claude `cache_control` + `thinking_blocks` preservation,
   Gemini `extra_content` preservation, and `session.usage` / `session.log` hooks.
4. Deterministic verification (`EvidenceGate`, `ExactInterval`, exhaustive finite
   domain sweeps), CSG branch/version/committee/Conatus governance, and ordered
   wrap-up ~240s before `agent_timeout_sec`.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import json
import os
import posixpath
import re
import shlex
import signal
import tempfile
import time
import uuid
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import openai
import yaml
from pydantic import BaseModel, Field

from csg_ledger import CSGWorkLedger, ConatusPolicy
from telemetry import TaskTelemetrySummary, TaskTelemetryTracker
from verifiers import (
    EvidenceGate,
    EvidenceOrigin,
    EvidenceRecord,
    VerificationReport,
    VerificationStatus,
    build_verification_certificate,
    evaluate_exact_interval_expr,
    verify_deliverable_file,
    verify_dimensional_consistency,
    verify_exhaustive_expression,
    verify_interval_containment,
    verify_numeric_tolerance,
    verify_python_verification_script,
)

# ------------------------------------------------------------------------------
# Configuration Models (Flat submission.yaml + env-first ablations)
# ------------------------------------------------------------------------------

DEFAULT_MODEL_API = "google-cloud/gemini-4-hydrogen"
MAX_EFFORT_MODELS = ("claude", "glm", "gpt-6", "deepseek-v4")
DIRECT_MCP_CHARS = 40_000
MAX_TOOLS = 128

CONTEXT_FULL_RE = re.compile(
    r"context.?(length|window|size|limit)|maximum context|too many tokens"
    r"|prompt is too long|maximum prompt length"
    r"|(input|prompt|request|messages?)\b[^.]{0,40}(too long|exceed)"
    r"|exceed[^.]{0,40}(token|context)",
    re.I,
)
UNSUPPORTED_RE = re.compile(
    r"unsupported|unrecogni[sz]ed|unknown|not supported|does not support"
    r"|not (allowed|permitted)|extra (inputs|fields)|unexpected",
    re.I,
)

CALL_FIELDS = {"index", "id", "type", "function"}
FUNCTION_FIELDS = {"name", "arguments"}
DELTA_FIELDS = {
    "role",
    "content",
    "tool_calls",
    "function_call",
    "refusal",
    "audio",
    "annotations",
    "reasoning_content",
    "reasoning",
}


class SubmissionMetaConfig(BaseModel):
    name: str = "ple-evidence-harness"
    version: str = "0.3.0"
    license: str = "MIT"
    ablation_tag: str = "baseline_evidence_gate"


class ServerConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8080
    max_concurrent_tasks: int = Field(default=8, ge=1, le=8)
    max_message_bytes: int = 16 * 1024 * 1024  # Official 16 MiB limit
    startup_timeout_sec: int = 120


class ModelConfig(BaseModel):
    model_api: str = DEFAULT_MODEL_API
    model_name: str = ""
    provider: str = "openai_compatible"  # openai_compatible | google_genai
    api_base_env: str = "MODEL_BASE_URL"
    api_key_env: str = "MODEL_API_KEY"
    temperature: float = 0.1
    max_output_tokens: int = 32_000
    request_timeout_sec: int = 1200
    max_retries: int = 5
    reasoning_effort: str = ""
    compact_at_tokens: int = 150_000
    cost_per_1m_input_usd: float = 0.0
    cost_per_1m_output_usd: float = 0.0


class AgentConfig(BaseModel):
    max_iterations: int = Field(default=80, ge=1)
    max_tool_calls: int = Field(default=200, ge=1)
    token_budget: int = Field(default=2_000_000, ge=1000)
    task_timeout_sec: int = Field(default=21_600, ge=30)
    cleanup_margin_sec: int = Field(default=240, ge=10)
    allow_external_network: bool = False
    command_timeout_sec: int = Field(default=120, ge=5)
    max_command_output_chars: int = 100_000
    max_file_read_bytes: int = 10_000_000
    enable_observability_nudges: bool = True
    enable_verified_checkpoints: bool = True
    error_rate_window: int = Field(default=12, ge=4)
    error_rate_threshold: float = Field(default=0.5, ge=0.1, le=1.0)


class VerificationConfig(BaseModel):
    enabled: bool = True
    require_evidence_gate: bool = True
    max_repair_rounds: int = Field(default=3, ge=0)
    run_dimensional_checks: bool = True
    run_syntax_and_schema_checks: bool = True
    enable_exact_intervals: bool = True


class TelemetryConfig(BaseModel):
    enabled: bool = True
    artifacts_dir: str = "/tmp/ple_telemetry"
    save_per_task_summary: bool = True
    save_event_stream: bool = True


class CSGConfig(BaseModel):
    enabled: bool = True
    require_committee_approval: bool = True
    conatus_rupture_threshold: int = Field(default=4, ge=2)
    conatus_hardening_factor: float = Field(default=1.6, ge=1.0)
    conatus_cooldown_ms: int = Field(default=15_000, ge=100)


class HarnessConfig(BaseModel):
    submission: SubmissionMetaConfig = Field(default_factory=SubmissionMetaConfig)
    server: ServerConfig = Field(default_factory=ServerConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    verification: VerificationConfig = Field(default_factory=VerificationConfig)
    telemetry: TelemetryConfig = Field(default_factory=TelemetryConfig)
    csg: CSGConfig = Field(default_factory=CSGConfig)


def normalize_model_name(model_api: str, explicit_name: str = "") -> str:
    """Return the bare model ID expected by the PLE gateway (`MODEL_NAME`)."""
    if explicit_name.strip():
        return explicit_name.strip()
    raw = model_api.strip()
    for prefix in (
        "google-cloud/",
        "openai-compatible/",
        "openai/",
        "anthropic/",
        "gemini/",
        "models/",
    ):
        if raw.startswith(prefix):
            return raw[len(prefix) :]
    return raw


def _bool_env(name: str) -> bool | None:
    val = os.environ.get(name)
    if val is None or not val.strip():
        return None
    return val.strip().lower() in ("1", "true", "yes", "on")


def load_harness_config(config_path: Path | None = None) -> HarnessConfig:
    """Load config from flat `submission.yaml` + official PLE environment variables."""
    path = config_path or Path(os.environ.get("PLE_CONFIG_PATH", "submission.yaml"))
    raw_yaml: dict[str, Any] = {}
    if path.exists():
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            raw_yaml = loaded

    # Support both official flat submission.yaml (`name`, `model_api`, `env`)
    # and structured local overrides in tests.
    structured: dict[str, Any] = {}
    for section in ("submission", "server", "model", "agent", "verification", "telemetry", "csg"):
        if isinstance(raw_yaml.get(section), dict):
            structured[section] = dict(raw_yaml[section])

    if isinstance(raw_yaml.get("name"), str):
        structured.setdefault("submission", {})["name"] = raw_yaml["name"]
    if isinstance(raw_yaml.get("model_api"), str):
        structured.setdefault("model", {})["model_api"] = raw_yaml["model_api"]

    yaml_env: dict[str, str] = {}
    if isinstance(raw_yaml.get("env"), dict):
        yaml_env = {str(k): str(v) for k, v in raw_yaml["env"].items() if v is not None}

    def get_env(key: str) -> str | None:
        return os.environ.get(key) if key in os.environ else yaml_env.get(key)

    cfg = HarnessConfig.model_validate(structured)

    if env_port := get_env("PORT"):
        cfg.server.port = int(env_port)
    if env_model_api := get_env("MODEL_API") or get_env("PLE_MODEL_API"):
        cfg.model.model_api = env_model_api
    if env_model_name := get_env("MODEL_NAME"):
        cfg.model.model_name = env_model_name
    if not cfg.model.model_name:
        cfg.model.model_name = normalize_model_name(cfg.model.model_api)
    if env_provider := get_env("PLE_MODEL_PROVIDER"):
        cfg.model.provider = env_provider
    if env_timeout := get_env("PLE_MODEL_TIMEOUT_SEC"):
        cfg.model.request_timeout_sec = int(env_timeout)
    if env_max_out := get_env("MAX_OUTPUT_TOKENS"):
        cfg.model.max_output_tokens = int(env_max_out)
    if env_compact := get_env("COMPACT_AT_TOKENS"):
        cfg.model.compact_at_tokens = int(env_compact)
    if env_effort := get_env("REASONING_EFFORT"):
        cfg.model.reasoning_effort = env_effort
    if env_ablation := get_env("PLE_ABLATION_TAG"):
        cfg.submission.ablation_tag = env_ablation
    if env_tel_dir := get_env("PLE_TELEMETRY_DIR"):
        cfg.telemetry.artifacts_dir = env_tel_dir
    if (b := _bool_env("PLE_TELEMETRY_ENABLED")) is not None or (
        "PLE_TELEMETRY_ENABLED" in yaml_env
    ):
        val = get_env("PLE_TELEMETRY_ENABLED")
        if val is not None:
            cfg.telemetry.enabled = val.lower() in ("1", "true", "yes")
    if (val := get_env("PLE_VERIFICATION_ENABLED")) is not None:
        cfg.verification.enabled = val.lower() in ("1", "true", "yes")
    if (val := get_env("PLE_EVIDENCE_GATE")) is not None:
        cfg.verification.require_evidence_gate = val.lower() in ("1", "true", "yes")
    if (val := get_env("PLE_OBSERVABILITY_NUDGES")) is not None:
        cfg.agent.enable_observability_nudges = val.lower() in ("1", "true", "yes")
    if (val := get_env("PLE_VERIFIED_CHECKPOINTS")) is not None:
        cfg.agent.enable_verified_checkpoints = val.lower() in ("1", "true", "yes")
    if (val := get_env("PLE_CSG_ENABLED")) is not None:
        cfg.csg.enabled = val.lower() in ("1", "true", "yes")
    if (val := get_env("PLE_CSG_COMMITTEE")) is not None:
        cfg.csg.require_committee_approval = val.lower() in ("1", "true", "yes")
    if env_iters := get_env("PLE_MAX_ITERATIONS"):
        cfg.agent.max_iterations = int(env_iters)
    if env_budget := get_env("PLE_TOKEN_BUDGET"):
        cfg.agent.token_budget = int(env_budget)
    if env_margin := get_env("PLE_CLEANUP_MARGIN_SEC"):
        cfg.agent.cleanup_margin_sec = int(env_margin)

    return cfg


# ------------------------------------------------------------------------------
# Resilience Primitives
# ------------------------------------------------------------------------------


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=path.name + ".tmp.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except FileNotFoundError:
            pass
        raise


class VerifiedCheckpoint:
    """Atomic checkpoint of verified engineering state (`best.json` + bounded history)."""

    MAX_HISTORY = 20

    def __init__(self, directory: Path) -> None:
        self.dir = directory
        self.best_path = self.dir / "best.json"
        self.history_dir = self.dir / "history"

    def save(self, payload: dict[str, Any], *, verified_by: str) -> dict[str, Any]:
        if not verified_by:
            raise ValueError("VerifiedCheckpoint requires non-empty `verified_by` evidence.")
        enriched = {
            **payload,
            "verified_by": verified_by,
            "saved_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        serialized = json.dumps(enriched, indent=2, sort_keys=True, ensure_ascii=False)
        digest8 = hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:8]
        enriched["checksum8"] = digest8
        serialized = json.dumps(enriched, indent=2, sort_keys=True, ensure_ascii=False)

        _atomic_write_text(self.best_path, serialized)
        self.history_dir.mkdir(parents=True, exist_ok=True)
        hist_file = self.history_dir / f"best-{digest8}.json"
        if not hist_file.exists():
            _atomic_write_text(hist_file, serialized)

        files = sorted(self.history_dir.glob("best-*.json"), key=lambda p: p.stat().st_mtime)
        for stale in files[: max(0, len(files) - self.MAX_HISTORY)]:
            with contextlib.suppress(OSError):
                stale.unlink()
        return enriched


class ErrorRateDetector:
    """Sliding-window tool/command failure detector."""

    def __init__(self, window: int = 12, min_events: int = 5, threshold: float = 0.5) -> None:
        self.window = window
        self.min_events = min_events
        self.threshold = threshold
        self._buf: deque[bool] = deque(maxlen=window)

    def add(self, ok: bool) -> bool:
        self._buf.append(ok)
        if len(self._buf) < self.min_events:
            return False
        return (self._buf.count(False) / len(self._buf)) >= self.threshold

    def error_rate(self) -> float:
        if not self._buf:
            return 0.0
        return self._buf.count(False) / len(self._buf)

    def reset(self) -> None:
        self._buf.clear()


class AdaptiveRepairController:
    """Tracks repair/check stalls and prunes futile repair loops."""

    def __init__(self, stall_limit: int = 3) -> None:
        self.stall_limit = stall_limit
        self._stalls: dict[str, int] = {}
        self.pruned: set[str] = set()
        self.recent_failures: deque[str] = deque(maxlen=12)

    def record_outcome(self, check_key: str, *, passed: bool, failure_detail: str = "") -> None:
        if passed:
            self._stalls[check_key] = 0
            return
        self._stalls[check_key] = self._stalls.get(check_key, 0) + 1
        if failure_detail:
            self.recent_failures.append(f"{check_key}: {failure_detail}")
        if self._stalls[check_key] >= self.stall_limit:
            self.pruned.add(check_key)

    def is_stalled(self, check_key: str) -> bool:
        return check_key in self.pruned


class CommandSafetyGate:
    """Deterministic pre-execution policy gate preventing external network or root wipes."""

    _EXTERNAL_NET_CMDS = (
        "curl ",
        "wget ",
        "pip install",
        "uv pip install",
        "apt-get install",
        "git clone http",
        "ssh ",
        "scp ",
    )
    _DESTRUCTIVE_CMDS = (
        "rm -rf /",
        "mkfs",
        ":(){ :|:& };:",
    )

    @classmethod
    def check(cls, command: str, *, allow_external_network: bool) -> tuple[bool, str | None]:
        lowered = f" {command.strip().lower()} "
        for pattern in cls._DESTRUCTIVE_CMDS:
            if pattern in lowered:
                return False, f"Blocked destructive command pattern: {pattern.strip()}"
        if not allow_external_network:
            for net_pat in cls._EXTERNAL_NET_CMDS:
                if net_pat in lowered:
                    return (
                        False,
                        f"Blocked external network command `{net_pat.strip()}` under offline PLE policy.",
                    )
        return True, None


@dataclass
class StepPlan:
    """Auditable, dynamically reprogrammable engineering workflow."""

    steps: list[dict[str, Any]] = field(
        default_factory=lambda: [
            {"step": "inspect", "status": "pending", "note": "Read workspace specs and deliverable paths"},
            {"step": "formulate", "status": "pending", "note": "Define governing equations and SI units"},
            {"step": "compute", "status": "pending", "note": "Run Python/SymPy and ExactInterval scripts"},
            {"step": "verify", "status": "pending", "note": "Pass EvidenceGate deterministic checks"},
            {"step": "deliver", "status": "pending", "note": "Write exact deliverables and submit"},
        ]
    )
    log: list[dict[str, Any]] = field(default_factory=list)

    def update(self, new_steps: list[dict[str, Any]], *, reason: str = "") -> list[dict[str, Any]]:
        cleaned: list[dict[str, Any]] = []
        for item in new_steps[:16]:
            if isinstance(item, dict) and item.get("step"):
                cleaned.append(
                    {
                        "step": str(item["step"]),
                        "status": str(item.get("status") or "pending"),
                        "note": str(item.get("note") or ""),
                    }
                )
        if cleaned:
            self.steps = cleaned
            self.log.append({"ts": time.time(), "reason": reason, "steps": list(cleaned)})
        return self.steps


# ------------------------------------------------------------------------------
# Normalized Task Request & Result Contracts
# ------------------------------------------------------------------------------


@dataclass(slots=True)
class InputFilePayload:
    path: str
    content_b64: str


@dataclass(slots=True)
class TaskRequest:
    task_id: str
    prompt: str
    workspace_dir: str | None = None
    expected_deliverables: list[str] = field(default_factory=list)
    input_files: list[InputFilePayload] = field(default_factory=list)
    timeout_sec: int | None = None
    model_api: str | None = None
    model_api_base: str | None = None
    ablation_overrides: dict[str, Any] = field(default_factory=dict)
    mcp_servers: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class HarnessResult:
    task_id: str
    run_id: str
    status: str  # "completed" | "failed" | "timeout"
    summary: str
    verification_report: VerificationReport
    deliverables: list[dict[str, Any]]
    telemetry: TaskTelemetrySummary
    error_category: str | None = None
    error_message: str | None = None


# ------------------------------------------------------------------------------
# Environment Backends (TaskBridge Official Container vs. Local Workspace)
# ------------------------------------------------------------------------------


class EnvironmentBackend(ABC):
    """Abstraction over official `taskbridge.Session` RPC and local test execution."""

    @property
    @abstractmethod
    def workspace_root(self) -> Path:
        """Local workspace or local mirror scratch root."""

    @abstractmethod
    async def read_file_bytes(self, path: str, *, max_bytes: int) -> bytes:
        """Read file bytes from the task container."""

    @abstractmethod
    async def write_file_bytes(self, path: str, data: bytes, *, append: bool = False) -> int:
        """Write or append file bytes into the task container and return byte size."""

    @abstractmethod
    async def list_dir(self, path: str = ".") -> list[dict[str, Any]]:
        """List directory entries inside the task container."""

    @abstractmethod
    async def run_command(self, command: str, *, timeout_sec: int) -> dict[str, Any]:
        """Run a shell command in the task container."""


class LocalWorkspaceBackend(EnvironmentBackend):
    """Executes file I/O and bounded subprocesses locally (used for unit tests)."""

    def __init__(
        self,
        workspace_root: Path,
        *,
        max_output_chars: int = 100_000,
        allow_external_network: bool = False,
    ) -> None:
        self._root = workspace_root.resolve()
        self._root.mkdir(parents=True, exist_ok=True)
        self._max_output_chars = max_output_chars
        self._allow_external_network = allow_external_network

    @property
    def workspace_root(self) -> Path:
        return self._root

    def resolve_path(self, rel_or_abs_path: str) -> Path:
        candidate = Path(rel_or_abs_path)
        if not candidate.is_absolute():
            candidate = self._root / candidate
        resolved = candidate.resolve()
        if not Path(rel_or_abs_path).is_absolute():
            try:
                resolved.relative_to(self._root)
            except ValueError as exc:
                raise PermissionError(
                    f"Path traversal outside workspace denied: {rel_or_abs_path}"
                ) from exc
        return resolved

    async def read_file_bytes(self, path: str, *, max_bytes: int) -> bytes:
        target = self.resolve_path(path)
        if not target.exists():
            raise FileNotFoundError(f"File not found: {target}")
        if not target.is_file():
            raise IsADirectoryError(f"Path is a directory, not a file: {target}")
        size = target.stat().st_size
        with target.open("rb") as fh:
            data = fh.read(max_bytes)
        if size > max_bytes:
            raise ValueError(f"File {target} ({size} bytes) exceeds read cap ({max_bytes} bytes).")
        return data

    async def write_file_bytes(self, path: str, data: bytes, *, append: bool = False) -> int:
        target = self.resolve_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        if append and target.exists():
            with target.open("ab") as fh:
                fh.write(data)
            return target.stat().st_size
        tmp_path = target.with_name(f".{target.name}.{uuid.uuid4().hex[:8]}.tmp")
        tmp_path.write_bytes(data)
        os.replace(tmp_path, target)
        return len(data)

    async def list_dir(self, path: str = ".") -> list[dict[str, Any]]:
        target = self.resolve_path(path)
        if not target.exists():
            raise FileNotFoundError(f"Directory not found: {target}")
        if not target.is_dir():
            raise NotADirectoryError(f"Path is not a directory: {target}")
        entries: list[dict[str, Any]] = []
        for child in sorted(target.iterdir(), key=lambda p: p.name)[:500]:
            try:
                stat = child.stat()
                entries.append(
                    {
                        "name": child.name,
                        "type": "dir" if child.is_dir() else "file",
                        "size_bytes": 0 if child.is_dir() else stat.st_size,
                    }
                )
            except OSError:
                continue
        return entries

    async def run_command(self, command: str, *, timeout_sec: int) -> dict[str, Any]:
        env = os.environ.copy()
        if not self._allow_external_network:
            env.setdefault("PIP_NO_INDEX", "1")
            env.setdefault("HF_HUB_OFFLINE", "1")
            env.setdefault("TRANSFORMERS_OFFLINE", "1")

        proc = await asyncio.create_subprocess_shell(
            command,
            cwd=str(self._root),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
            start_new_session=True,
        )
        timed_out = False
        try:
            stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_sec)
        except TimeoutError:
            timed_out = True
            with contextlib.suppress(ProcessLookupError):
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            stdout_b, stderr_b = await proc.communicate()

        stdout = stdout_b.decode("utf-8", errors="replace")
        stderr = stderr_b.decode("utf-8", errors="replace")
        cap = self._max_output_chars
        if len(stdout) > cap:
            stdout = stdout[: cap // 2] + "\n...[truncated]...\n" + stdout[-cap // 2 :]
        if len(stderr) > cap:
            stderr = stderr[: cap // 2] + "\n...[truncated]...\n" + stderr[-cap // 2 :]

        return {
            "exit_code": -1 if timed_out else (proc.returncode or 0),
            "timed_out": timed_out,
            "stdout": stdout,
            "stderr": stderr,
        }


class TaskBridgeBackend(EnvironmentBackend):
    """Official PLE container backend translating operations to `taskbridge.Session`."""

    def __init__(self, session: Any, *, local_scratch_dir: Path) -> None:
        self.session = session
        self._scratch = local_scratch_dir.resolve()
        self._scratch.mkdir(parents=True, exist_ok=True)
        self._workdir = str(getattr(session, "workdir", None) or "/app")

    @property
    def workspace_root(self) -> Path:
        return self._scratch

    def resolve_container_path(self, path: str) -> str:
        clean = path.strip() or "."
        if clean.startswith("/"):
            return posixpath.normpath(clean)
        return posixpath.normpath(posixpath.join(self._workdir, clean))

    def _mirror_path(self, container_path: str) -> Path:
        rel = container_path.lstrip("/") or "root_file"
        mirror = (self._scratch / rel).resolve()
        mirror.parent.mkdir(parents=True, exist_ok=True)
        return mirror

    async def read_file_bytes(self, path: str, *, max_bytes: int) -> bytes:
        cpath = self.resolve_container_path(path)
        raw: bytes = await self.session.read_file(cpath)
        if len(raw) > max_bytes:
            raise ValueError(f"Remote file {cpath} ({len(raw)} bytes) exceeds cap {max_bytes}.")
        self._mirror_path(cpath).write_bytes(raw)
        return raw

    async def write_file_bytes(self, path: str, data: bytes, *, append: bool = False) -> int:
        cpath = self.resolve_container_path(path)
        size = int(await self.session.write_file(cpath, data, append=append))
        mirror = self._mirror_path(cpath)
        if append and mirror.exists():
            with mirror.open("ab") as fh:
                fh.write(data)
        else:
            mirror.write_bytes(data)
        return size

    async def list_dir(self, path: str = ".") -> list[dict[str, Any]]:
        """List directory contents inside the task container using `exec` (protocol has no list_dir)."""
        cpath = self.resolve_container_path(path)
        qpath = shlex.quote(cpath)
        py_cmd = (
            f"python3 -c 'import json, os, sys; p = sys.argv[1]; "
            f"print(json.dumps([dict(name=e.name, type=\"dir\" if e.is_dir() else \"file\", "
            f"size_bytes=0 if e.is_dir() else e.stat().st_size) for e in sorted(os.scandir(p), key=lambda x: x.name)[:500]]))' {qpath} "
            f"|| ls -la {qpath}"
        )
        res = await self.run_command(py_cmd, timeout_sec=30)
        stdout = (res.get("stdout") or "").strip()
        if res.get("exit_code") == 0 and stdout.startswith("["):
            with contextlib.suppress(ValueError):
                parsed = json.loads(stdout)
                if isinstance(parsed, list):
                    return parsed
        return [{"raw_listing": stdout, "exit_code": res.get("exit_code")}]

    async def run_command(self, command: str, *, timeout_sec: int) -> dict[str, Any]:
        cap = int((getattr(self.session, "limits", {}) or {}).get("exec_timeout_sec") or 600)
        t_sec = max(1, min(int(timeout_sec), cap))
        res = await self.session.exec(command, timeout_sec=t_sec)
        return {
            "exit_code": int(res.get("exit_code", -1)),
            "timed_out": bool(res.get("timed_out", False)),
            "truncated": bool(res.get("truncated", False)),
            "stdout": str(res.get("output") or ""),
            "stderr": "",
        }


# ------------------------------------------------------------------------------
# Streaming Model Client (Official Gateway / OpenAI SDK / Gemini Fallback)
# ------------------------------------------------------------------------------


@dataclass(slots=True)
class ToolCallRequest:
    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str = "{}"
    extra: dict[str, Any] = field(default_factory=dict)
    function_extra: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ModelTurn:
    assistant_text: str
    tool_calls: list[ToolCallRequest]
    prompt_tokens: int
    completion_tokens: int
    cache_read_tokens: int
    finish_reason: str
    assistant_message: dict[str, Any]


class ModelClientError(RuntimeError):
    """Raised on unrecoverable model provider / proxy errors."""


class StreamCutError(RuntimeError):
    """Raised when a streamed response drops before sending a finish reason."""


class StreamBadRequestError(RuntimeError):
    """Raised when an SSE stream carries a 400-equivalent error event."""


def _extra_fields(part: Any, known: set[str]) -> dict[str, Any]:
    fields = getattr(part, "model_extra", None) or {}
    return {k: v for k, v in fields.items() if k not in known and v is not None}


def _thinking_blocks(blocks: list[dict[str, Any]], new: list[Any]) -> list[dict[str, Any]]:
    out = [dict(b) for b in blocks]
    for b in new:
        if not isinstance(b, dict):
            continue
        last = out[-1] if out else None
        if (
            last is None
            or last.get("signature")
            or last.get("data")
            or b.get("data")
            or last.get("type") != b.get("type")
        ):
            out.append(dict(b))
            continue
        last["thinking"] = (last.get("thinking") or "") + (b.get("thinking") or "")
        if b.get("signature"):
            last["signature"] = b["signature"]
    return out


def _merged(old: Any, new: Any, key: str = "") -> Any:
    if key == "thinking_blocks" and isinstance(new, list):
        return _thinking_blocks(old if isinstance(old, list) else [], new)
    if isinstance(old, dict) and isinstance(new, dict):
        return {**old, **{k: _merged(old.get(k), v, k) for k, v in new.items()}}
    if isinstance(old, list) and isinstance(new, list):
        return old + new
    return new


def _signed_block(block: Any) -> bool:
    return isinstance(block, dict) and bool(block.get("signature") or block.get("data"))


def _drop_unsigned_thinking(msg: dict[str, Any]) -> dict[str, Any]:
    if isinstance(msg.get("thinking_blocks"), list):
        msg["thinking_blocks"] = [b for b in msg["thinking_blocks"] if _signed_block(b)]
    fields = msg.get("provider_specific_fields")
    if isinstance(fields, dict) and isinstance(fields.get("thinking_blocks"), list):
        msg["provider_specific_fields"] = {
            **fields,
            "thinking_blocks": [b for b in fields["thinking_blocks"] if _signed_block(b)],
        }
    return msg


def _strip_think_tags(text: str) -> str:
    return re.sub(r"<think>.*?(</think>|$)", "", text or "", flags=re.S).strip()


class _StreamReply:
    """Accumulates streamed Chat Completions deltas & provider extra metadata."""

    def __init__(self) -> None:
        self.text = ""
        self.reasoning = ""
        self.calls: dict[int, dict[str, Any]] = {}
        self.extra: dict[str, Any] = {}
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.cache_read_tokens = 0
        self.finish_reason: str | None = None
        self._by_index: dict[int, int] = {}
        self._by_id: dict[str, int] = {}
        self._last: int | None = None

    @staticmethod
    def _another_call(call: dict[str, Any], name: str) -> bool:
        if not call["name"]:
            return False
        if name != call["name"]:
            return True
        try:
            return isinstance(json.loads(call["arguments"]), dict)
        except ValueError:
            return False

    def add_call(self, part: Any) -> None:
        index = getattr(part, "index", None)
        call_id = getattr(part, "id", None) or ""
        function = getattr(part, "function", None)
        name = (getattr(function, "name", None) or "") if function else ""

        key = self._by_index.get(index) if index is not None else None
        if key is not None and call_id and self.calls[key]["id"] not in ("", call_id):
            key = None
        if key is not None and not call_id and name and self._another_call(self.calls[key], name):
            key = None
        if key is None and call_id:
            key = self._by_id.get(call_id)
        if (
            key is None
            and index is None
            and not call_id
            and self._last is not None
            and not (name and self._another_call(self.calls[self._last], name))
        ):
            key = self._last
        if key is None:
            key = len(self.calls)
            self.calls[key] = {
                "id": "",
                "name": "",
                "arguments": "",
                "extra": {},
                "function_extra": {},
            }
        if index is not None:
            self._by_index[index] = key
        if call_id:
            self._by_id[call_id] = key

        call = self.calls[key]
        call["id"] = call["id"] or call_id
        call["name"] = call["name"] or name
        if function:
            call["arguments"] += getattr(function, "arguments", None) or ""
            call["function_extra"] = _merged(
                call["function_extra"], _extra_fields(function, FUNCTION_FIELDS)
            )
        call["extra"] = _merged(call["extra"], _extra_fields(part, CALL_FIELDS))
        self._last = key

    def to_message(self) -> dict[str, Any]:
        msg: dict[str, Any] = {**self.extra, "role": "assistant", "content": self.text or None}
        if self.calls:
            msg["tool_calls"] = [
                {
                    **c["extra"],
                    "id": c["id"] or f"call_{uuid.uuid4().hex[:8]}",
                    "type": "function",
                    "function": {
                        **c["function_extra"],
                        "name": c["name"],
                        "arguments": c["arguments"],
                    },
                }
                for c in self.calls.values()
            ]
        if self.reasoning:
            msg["reasoning_content"] = self.reasoning
        return _drop_unsigned_thinking(msg)


def _mark_claude_cache(messages: list[dict[str, Any]], model_name: str) -> list[dict[str, Any]]:
    if "claude" not in model_name.lower():
        return messages
    out = list(messages)
    cache = {"type": "ephemeral"}
    for idx in {0, len(out) - 1}:
        if 0 <= idx < len(out):
            m = out[idx]
            content = m.get("content")
            if isinstance(content, str) and content:
                out[idx] = {**m, "content": [{"type": "text", "text": content, "cache_control": cache}]}
    return out


class ModelClient:
    """Async streaming model client aligned with PLE's model gateway."""

    def __init__(
        self,
        config: ModelConfig,
        *,
        model_override: str | None = None,
        api_base_override: str | None = None,
    ) -> None:
        self.config = config
        raw_model = model_override or config.model_name or config.model_api
        self.model_name = normalize_model_name(raw_model)
        self.api_base = (
            api_base_override
            or os.environ.get("MODEL_BASE_URL", "").strip()
            or os.environ.get("OPENAI_BASE_URL", "").strip()
            or os.environ.get(config.api_base_env, "").strip()
        )
        self.api_key = (
            os.environ.get("MODEL_API_KEY", "").strip()
            or os.environ.get("OPENAI_API_KEY", "").strip()
            or os.environ.get("GEMINI_API_KEY", "").strip()
            or os.environ.get(config.api_key_env, "").strip()
            or "none"
        )
        if not self.api_base:
            if config.provider == "google_genai":
                self.api_base = os.environ.get(
                    "GOOGLE_GEMINI_BASE_URL",
                    "https://generativelanguage.googleapis.com/v1beta",
                ).strip()
            else:
                self.api_base = "http://127.0.0.1:4000/v1"

        self._use_max_tokens_legacy = False
        self._drop_reasoning_effort = False
        self._max_output = max(1024, config.max_output_tokens)
        self._effort = config.reasoning_effort or (
            "max" if any(m in self.model_name.lower() for m in MAX_EFFORT_MODELS) else "high"
        )
        self._openai = openai.AsyncOpenAI(
            base_url=self.api_base,
            api_key=self.api_key,
            max_retries=0,
            timeout=float(max(300, config.request_timeout_sec)),
        )
        self._http = httpx.AsyncClient(timeout=float(max(300, config.request_timeout_sec)))

    async def close(self) -> None:
        await self._openai.close()
        await self._http.aclose()

    def _remedy(self, error_text: str) -> bool:
        if "max_completion_tokens" in error_text and not self._use_max_tokens_legacy:
            self._use_max_tokens_legacy = True
            return True
        if (
            self._effort
            and "reasoning_effort" in error_text
            and UNSUPPORTED_RE.search(error_text)
            and not self._drop_reasoning_effort
        ):
            self._drop_reasoning_effort = True
            return True
        if self._max_output > 4096 and ("max_tokens" in error_text or "max_completion_tokens" in error_text):
            self._max_output = max(4096, self._max_output // 2)
            return True
        return False

    async def generate_turn(
        self,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        tool_choice: str = "auto",
        deadline_monotonic: float | None = None,
    ) -> ModelTurn:
        retry_waits = (5, 15, 30, 60, 120)
        last_exc: Exception | None = None

        for attempt in range(min(self.config.max_retries + 1, len(retry_waits) + 1)):
            try:
                if self.config.provider == "google_genai" and not os.environ.get("OPENAI_BASE_URL"):
                    return await self._call_google_genai(
                        system_prompt, messages, tools, deadline_monotonic=deadline_monotonic
                    )
                return await self._stream_openai_chat(
                    system_prompt,
                    messages,
                    tools,
                    tool_choice=tool_choice,
                    deadline_monotonic=deadline_monotonic,
                )
            except openai.APIStatusError as exc:
                msg = str(exc)
                if exc.status_code == 400:
                    if CONTEXT_FULL_RE.search(msg):
                        raise ModelClientError(f"context_full: {msg[:600]}") from exc
                    if self._remedy(msg):
                        continue
                    raise ModelClientError(f"Model API HTTP 400: {msg[:600]}") from exc
                if exc.status_code in (408, 409, 429) or exc.status_code >= 500:
                    last_exc = exc
                else:
                    raise ModelClientError(f"Model API HTTP {exc.status_code}: {msg[:600]}") from exc
            except StreamBadRequestError as exc:
                msg = str(exc)
                if CONTEXT_FULL_RE.search(msg):
                    raise ModelClientError(f"context_full: {msg[:600]}") from exc
                if self._remedy(msg):
                    continue
                raise ModelClientError(f"Stream bad request: {msg[:600]}") from exc
            except (openai.APIError, StreamCutError, httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc

            if attempt >= len(retry_waits) or attempt >= self.config.max_retries:
                break
            wait_sec = retry_waits[attempt]
            if deadline_monotonic is not None and (time.monotonic() + wait_sec) >= deadline_monotonic:
                break
            await asyncio.sleep(wait_sec)

        raise ModelClientError(f"Model request failed after retries: {last_exc}")

    async def _stream_openai_chat(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        tool_choice: str = "auto",
        deadline_monotonic: float | None = None,
    ) -> ModelTurn:
        full_messages = _mark_claude_cache(
            [{"role": "system", "content": system_prompt}, *messages],
            self.model_name,
        )
        token_key = "max_tokens" if self._use_max_tokens_legacy else "max_completion_tokens"
        kwargs: dict[str, Any] = {
            "model": self.model_name,
            "messages": full_messages,
            token_key: self._max_output,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if "claude" not in self.model_name.lower():
            kwargs["temperature"] = self.config.temperature
        if self._effort and not self._drop_reasoning_effort:
            kwargs["reasoning_effort"] = self._effort
        if tools and tool_choice != "none":
            kwargs["tools"] = [{"type": "function", "function": t} for t in tools]
            kwargs["tool_choice"] = tool_choice

        reply = _StreamReply()
        call_timeout = None
        if deadline_monotonic is not None:
            call_timeout = max(5.0, deadline_monotonic - time.monotonic())

        async def _consume() -> None:
            stream = await self._openai.chat.completions.create(**kwargs)
            async with stream:
                async for chunk in stream:
                    err = getattr(chunk, "error", None)
                    if err:
                        err_text = str(err)
                        if isinstance(err, dict):
                            err_text = f"{err.get('code') or err.get('type') or ''}: {err.get('message') or err}"
                        if "invalid_request" in err_text.lower() or CONTEXT_FULL_RE.search(err_text):
                            raise StreamBadRequestError(err_text)
                        raise StreamCutError(err_text)
                    if chunk.usage:
                        reply.prompt_tokens = int(getattr(chunk.usage, "prompt_tokens", 0) or 0)
                        reply.completion_tokens = int(getattr(chunk.usage, "completion_tokens", 0) or 0)
                        details = getattr(chunk.usage, "prompt_tokens_details", None)
                        reply.cache_read_tokens = int(getattr(details, "cached_tokens", 0) or 0)
                    if not chunk.choices:
                        continue
                    choice = chunk.choices[0]
                    if choice.finish_reason:
                        reply.finish_reason = choice.finish_reason
                    delta = choice.delta
                    if not delta:
                        continue
                    if delta.content:
                        reply.text += delta.content
                    rc = getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None)
                    if rc:
                        reply.reasoning += str(rc)
                    for k, v in _extra_fields(delta, DELTA_FIELDS).items():
                        reply.extra[k] = _merged(reply.extra.get(k), v, k)
                    for tc in delta.tool_calls or ():
                        reply.add_call(tc)

        if call_timeout is not None:
            await asyncio.wait_for(_consume(), timeout=call_timeout)
        else:
            await _consume()

        if reply.finish_reason is None:
            raise StreamCutError("Stream ended without a finish_reason.")

        parsed_calls: list[ToolCallRequest] = []
        for c in reply.calls.values():
            raw_args = c["arguments"] or "{}"
            try:
                args = json.loads(raw_args)
                if not isinstance(args, dict):
                    args = {"_raw_arguments": raw_args}
                    c["arguments"] = "{}"
                else:
                    c["arguments"] = json.dumps(args, ensure_ascii=False)
            except json.JSONDecodeError:
                args = {"_raw_arguments": str(raw_args)}
                c["arguments"] = "{}"
            parsed_calls.append(
                ToolCallRequest(
                    id=c["id"] or f"call_{uuid.uuid4().hex[:8]}",
                    name=c["name"],
                    arguments=args,
                    raw_arguments=c["arguments"],
                    extra=c["extra"],
                    function_extra=c["function_extra"],
                )
            )

        return ModelTurn(
            assistant_text=_strip_think_tags(reply.text),
            tool_calls=parsed_calls,
            prompt_tokens=reply.prompt_tokens,
            completion_tokens=reply.completion_tokens,
            cache_read_tokens=reply.cache_read_tokens,
            finish_reason=reply.finish_reason,
            assistant_message=reply.to_message(),
        )

    async def _call_google_genai(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        deadline_monotonic: float | None = None,
    ) -> ModelTurn:
        url = f"{self.api_base.rstrip('/')}/models/{self.model_name}:generateContent"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key and self.api_key != "none":
            headers["x-goog-api-key"] = self.api_key

        contents: list[dict[str, Any]] = []
        for m in messages:
            role = "model" if m["role"] == "assistant" else "user"
            parts: list[dict[str, Any]] = []
            if m["role"] == "tool":
                parts.append(
                    {
                        "functionResponse": {
                            "name": m.get("name", "tool"),
                            "response": {"result": m.get("content", "")},
                        }
                    }
                )
            else:
                if m.get("content"):
                    parts.append({"text": str(m["content"])})
                for tc in m.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    raw_args = fn.get("arguments") or "{}"
                    args_obj = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    parts.append({"functionCall": {"name": fn.get("name"), "args": args_obj}})
            if parts:
                contents.append({"role": role, "parts": parts})

        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": contents,
            "generationConfig": {
                "temperature": self.config.temperature,
                "maxOutputTokens": self._max_output,
            },
        }
        if tools:
            payload["tools"] = [{"functionDeclarations": tools}]

        timeout_sec = (
            max(10.0, deadline_monotonic - time.monotonic())
            if deadline_monotonic is not None
            else float(self.config.request_timeout_sec)
        )
        resp = await self._http.post(url, headers=headers, json=payload, timeout=timeout_sec)
        resp.raise_for_status()
        data = resp.json()

        candidates = data.get("candidates") or []
        if not candidates:
            raise ModelClientError("Gemini response contained no candidates.")
        cand = candidates[0]
        parts = (cand.get("content") or {}).get("parts") or []
        text_chunks: list[str] = []
        parsed_calls: list[ToolCallRequest] = []
        for part in parts:
            if "text" in part:
                text_chunks.append(str(part["text"]))
            if "functionCall" in part:
                fc = part["functionCall"]
                parsed_calls.append(
                    ToolCallRequest(
                        id=f"call_{uuid.uuid4().hex[:8]}",
                        name=str(fc.get("name") or ""),
                        arguments=dict(fc.get("args") or {}),
                    )
                )

        usage = data.get("usageMetadata") or {}
        text = "\n".join(text_chunks).strip()
        assistant_msg: dict[str, Any] = {"role": "assistant", "content": text or None}
        if parsed_calls:
            assistant_msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                    },
                }
                for tc in parsed_calls
            ]
        return ModelTurn(
            assistant_text=text,
            tool_calls=parsed_calls,
            prompt_tokens=int(usage.get("promptTokenCount") or 0),
            completion_tokens=int(usage.get("candidatesTokenCount") or 0),
            cache_read_tokens=int(usage.get("cachedContentTokenCount") or 0),
            finish_reason=str(cand.get("finishReason") or "STOP"),
            assistant_message=assistant_msg,
        )


# ------------------------------------------------------------------------------
# Tool Schema & Agent Harness Orchestrator
# ------------------------------------------------------------------------------

AGENT_TOOL_DECLARATIONS: list[dict[str, Any]] = [
    {
        "name": "list_dir",
        "description": "List files and directories inside the task container workspace.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative or absolute directory path."}
            },
            "required": ["path"],
        },
    },
    {
        "name": "read_file",
        "description": "Read a workspace file from the task container (UTF-8 text slices or base64).",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "encoding": {"type": "string", "enum": ["utf-8", "base64"]},
                "start_line": {"type": "integer", "minimum": 1},
                "end_line": {"type": "integer", "minimum": 1},
            },
            "required": ["path"],
        },
    },
    {
        "name": "write_file",
        "description": "Write or append a deliverable or script file in the task container.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
                "encoding": {"type": "string", "enum": ["utf-8", "base64"]},
                "append": {"type": "boolean"},
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "run_command",
        "description": "Execute a bash/Python/engineering script command inside the task container.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "timeout_sec": {"type": "integer", "minimum": 1, "maximum": 600},
            },
            "required": ["command"],
        },
    },
    {
        "name": "eval_exact_interval",
        "description": (
            "Evaluate an engineering formula with exact rational & certified interval "
            "arithmetic (`ExactInterval`), propagating tolerances `[val - err, val + err]` "
            "with zero floating-point rounding drift. Supports +, -, *, /, **, sqrt, exp, log, abs."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {"type": "string"},
                "variables": {
                    "type": "object",
                    "description": "Map of variable name to scalar string/number or {value, err}.",
                },
                "digits": {"type": "integer", "minimum": 4, "maximum": 60},
            },
            "required": ["expression"],
        },
    },
    {
        "name": "exhaustive_check",
        "description": (
            "Exhaustively verify a boolean/inequality engineering condition over a finite "
            "parameter grid (load cases, discrete sections, boundary conditions)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "check_id": {"type": "string"},
                "target": {"type": "string"},
                "condition_expr": {"type": "string"},
                "domains": {"type": "object"},
            },
            "required": ["check_id", "target", "condition_expr", "domains"],
        },
    },
    {
        "name": "verify_calculation",
        "description": (
            "Run deterministic verification (dimensional consistency, numeric bounds/tolerance, "
            "exact rational interval containment, or a Python script inside the task container) "
            "and record formal evidence."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "check_id": {"type": "string"},
                "target": {"type": "string"},
                "python_script": {"type": "string"},
                "lhs_unit": {"type": "string"},
                "rhs_unit": {"type": "string"},
                "actual_value": {"type": "number"},
                "expected_value": {"type": "number"},
                "rel_tol": {"type": "number"},
                "min_value": {"type": "number"},
                "max_value": {"type": "number"},
                "exact_interval_expr": {"type": "string"},
                "variables": {"type": "object"},
                "allowed_min": {"type": "number"},
                "allowed_max": {"type": "number"},
            },
            "required": ["check_id", "target"],
        },
    },
    {
        "name": "update_step_plan",
        "description": "Record or dynamically reorder the engineering step plan with audit trace.",
        "parameters": {
            "type": "object",
            "properties": {
                "reason": {"type": "string"},
                "steps": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "step": {"type": "string"},
                            "status": {"type": "string"},
                            "note": {"type": "string"},
                        },
                        "required": ["step"],
                    },
                },
            },
            "required": ["steps"],
        },
    },
    {
        "name": "save_verified_checkpoint",
        "description": "Atomically save an intermediate verified deliverable snapshot (`best.json`).",
        "parameters": {
            "type": "object",
            "properties": {
                "summary": {"type": "string"},
                "deliverable_paths": {"type": "array", "items": {"type": "string"}},
                "metrics": {"type": "object"},
            },
            "required": ["summary"],
        },
    },
    {
        "name": "csg_manage_work",
        "description": (
            "Manage CSG versioned engineering branches, authored commits, committee promotion, "
            "and access-controlled work records (`create_branch`, `checkout_branch`, `commit`, "
            "`promote_branch`, `read_records`, `verify_chain`)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": [
                        "create_branch",
                        "checkout_branch",
                        "commit",
                        "promote_branch",
                        "read_records",
                        "verify_chain",
                    ],
                },
                "branch_name": {"type": "string"},
                "from_branch": {"type": "string"},
                "summary": {"type": "string"},
                "deliverable_paths": {"type": "array", "items": {"type": "string"}},
                "reason": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 100},
            },
            "required": ["action"],
        },
    },
    {
        "name": "submit_final_answer",
        "description": "Declare that deliverables are written and trigger final Evidence Gate evaluation.",
        "parameters": {
            "type": "object",
            "properties": {
                "summary": {"type": "string"},
                "deliverable_paths": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["summary", "deliverable_paths"],
        },
    },
]

MCP_CATALOG_TOOLS: list[dict[str, Any]] = [
    {
        "name": "mcp_find",
        "description": "Search available task MCP tools by name or keywords and return schemas.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
    {
        "name": "mcp_call",
        "description": "Invoke one of the task container's MCP tools.",
        "parameters": {
            "type": "object",
            "properties": {
                "tool": {"type": "string", "description": "Exact MCP tool name (`server__tool`)."},
                "arguments": {"type": "object"},
            },
            "required": ["tool", "arguments"],
        },
    },
]

SYSTEM_PROMPT = """You are an autonomous physical-engineering solver operating inside an isolated Linux task container (2 CPU, 4 GB RAM, offline evaluation environment).

Operating Discipline:
1. INSPECT FIRST: Use `list_dir` and `read_file` to inspect all workspace specs, spreadsheets, drawings, scripts, and exact required deliverable paths before making assumptions. Record your plan via `update_step_plan`.
2. BRANCH & AUTHORSHIP GOVERNANCE (CSG): Use `csg_manage_work` to isolate experimental formulations (`explore/...`) or repair iterations (`repair/...`), commit milestones, and read access-scoped work records. If `ConatusProtection` enters cooldown on a branch, switch branches and revise your equations.
3. FORMULATE & COMPUTE: Write explicit governing equations, boundary conditions, and SI units. Compute all numbers via `run_command` (Python/SymPy) and `eval_exact_interval` (exact rational + certified interval error propagation). Produce office/binary deliverables (pdf, docx, xlsx, step) using code inside the task container.
4. EVIDENCE GATE: Never claim a result or deliverable is verified without running deterministic checks (`verify_calculation`, `exhaustive_check`, and re-opening/reading deliverables) confirming exit code 0, finite values, unit consistency, and exact target file paths.
5. CHECKPOINT & ADAPT: Save verified milestones with `save_verified_checkpoint`.
6. FINALIZE CLEANLY: Call `submit_final_answer` with exact deliverable paths and a clear technical summary listing every delivered file path and key quantitative results."""


class PLEAgentHarness:
    """Executes a single PLE engineering task from ingestion to evidence-gated completion."""

    def __init__(self, config: HarnessConfig, *, run_id: str | None = None) -> None:
        self.config = config
        self.run_id = run_id or f"run_{uuid.uuid4().hex[:10]}"

    def _effective_config(self, request: TaskRequest) -> HarnessConfig:
        if not request.ablation_overrides:
            return self.config
        merged = self.config.model_dump()
        for section, values in request.ablation_overrides.items():
            if section in merged and isinstance(merged[section], dict) and isinstance(values, dict):
                merged[section].update(values)
        return HarnessConfig.model_validate(merged)

    @staticmethod
    def _compact_messages(messages: list[dict[str, Any]]) -> bool:
        """Trim older tool outputs while preserving unread tool results and Claude blocks."""
        last_asst = max((i for i, m in enumerate(messages) if m.get("role") == "assistant"), default=0)
        unread_ids = {id(m) for m in messages[last_asst:] if m.get("role") == "tool"}
        tool_indices = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
        changed = False
        for idx in tool_indices[:-12]:
            if id(messages[idx]) in unread_ids:
                continue
            content = str(messages[idx].get("content") or "")
            if len(content) > 600:
                messages[idx]["content"] = (
                    content[:400] + "\n[... removed to save context; re-run tool if needed ...]"
                )
                changed = True
        if changed:
            return True
        # Fallback: drop oldest middle turns cleanly on assistant boundary.
        if len(messages) > 12:
            cut = max(3, len(messages) // 2)
            while cut < len(messages) - 2 and messages[cut].get("role") == "tool":
                cut += 1
            if 3 < cut < len(messages) - 1:
                messages[1:cut] = [
                    {
                        "role": "user",
                        "content": "[Context compacted: earlier turns trimmed to fit model context window.]",
                    }
                ]
                return True
        return False

    async def run_task(
        self,
        request: TaskRequest,
        backend: EnvironmentBackend,
        *,
        mcp_tools: list[dict[str, Any]] | None = None,
        mcp_caller: Callable[[str, dict[str, Any]], Awaitable[str]] | None = None,
        mcp_finder: Callable[[str], str] | None = None,
        mcp_prompt_note: str = "",
        on_log: Callable[[str], Awaitable[None]] | None = None,
        on_usage: Callable[[str, int, int, int], Awaitable[None]] | None = None,
        on_progress_summary: Callable[[str], None] | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> HarnessResult:
        cfg = self._effective_config(request)
        model_api = request.model_api or cfg.model.model_api
        model_name = normalize_model_name(model_api, cfg.model.model_name)

        async def emit_log(text: str) -> None:
            if on_log is not None:
                with contextlib.suppress(Exception):
                    await on_log(text[:20000])

        tracker = TaskTelemetryTracker(
            run_id=self.run_id,
            task_id=request.task_id,
            ablation_tag=cfg.submission.ablation_tag,
            model_api=model_api,
            artifacts_dir=Path(cfg.telemetry.artifacts_dir),
            cost_per_1m_input_usd=cfg.model.cost_per_1m_input_usd,
            cost_per_1m_output_usd=cfg.model.cost_per_1m_output_usd,
            enabled=cfg.telemetry.enabled,
            save_event_stream=cfg.telemetry.save_event_stream,
            save_per_task_summary=cfg.telemetry.save_per_task_summary,
        )
        tracker.record_event(
            "task_started",
            {
                "expected_deliverables": request.expected_deliverables,
                "mcp_server_count": len(request.mcp_servers),
            },
        )
        await emit_log(f"start task={request.task_id} model={model_name} mcp={len(request.mcp_servers)}")

        # Materialize any optional inline base64 input files (mainly for local tests).
        try:
            for item in request.input_files:
                raw = base64.b64decode(item.content_b64, validate=True)
                await backend.write_file_bytes(item.path, raw)
        except Exception as exc:
            report = EvidenceGate.evaluate([], require_evidence_gate=True)
            summary = tracker.finalize(
                status="failed",
                verification_status=VerificationStatus.REFUTED.value,
                counts=report.counts,
                error_category="invalid_input_payload",
                error_message=str(exc),
            )
            return HarnessResult(
                task_id=request.task_id,
                run_id=self.run_id,
                status="failed",
                summary=f"Failed to decode input base64 payload: {exc}",
                verification_report=report,
                deliverables=[],
                telemetry=summary,
                error_category="invalid_input_payload",
                error_message=str(exc),
            )

        timeout_budget = min(
            request.timeout_sec or cfg.agent.task_timeout_sec,
            cfg.agent.task_timeout_sec,
        )
        margin = min(cfg.agent.cleanup_margin_sec, max(10, int(timeout_budget * 0.25)))
        hard_deadline = time.monotonic() + max(10, timeout_budget - margin)

        model_client = ModelClient(
            cfg.model,
            model_override=model_name,
            api_base_override=request.model_api_base,
        )
        evidence_records: list[EvidenceRecord] = []
        declared_deliverables: list[str] = list(request.expected_deliverables)
        written_files_seen: list[str] = []
        step_plan = StepPlan()
        error_detector = ErrorRateDetector(
            window=cfg.agent.error_rate_window,
            threshold=cfg.agent.error_rate_threshold,
        )
        repair_ctrl = AdaptiveRepairController(stall_limit=max(2, cfg.verification.max_repair_rounds))
        safe_task = "".join(
            ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in request.task_id
        )
        checkpoint = VerifiedCheckpoint(
            Path(cfg.telemetry.artifacts_dir) / self.run_id / f"ckpt_{safe_task}"
        )

        solver_id = f"model:{model_name}"
        verifier_id = "verifier:evidence_gate"
        orchestrator_id = "orchestrator:harness"
        csg: CSGWorkLedger | None = None
        if cfg.csg.enabled:
            csg = CSGWorkLedger(
                task_id=request.task_id,
                run_id=self.run_id,
                storage_dir=Path(cfg.telemetry.artifacts_dir) / self.run_id / f"csg_{safe_task}",
                require_committee_approval=cfg.csg.require_committee_approval,
                conatus_policy=ConatusPolicy(
                    rupture_threshold=cfg.csg.conatus_rupture_threshold,
                    hardening_factor=cfg.csg.conatus_hardening_factor,
                    cooldown_ms=cfg.csg.conatus_cooldown_ms,
                ),
            )
            csg.register_author(
                author_id=solver_id,
                role="solver",
                model_api=model_api,
                allowed_branches={"*"},
                access_level="branch_scoped",
            )
            csg.register_author(
                author_id=verifier_id,
                role="verifier",
                model_api="deterministic",
                allowed_branches={"*"},
                access_level="restricted_audit",
            )
            csg.register_author(
                author_id=orchestrator_id,
                role="orchestrator",
                model_api="harness",
                allowed_branches={"*"},
                access_level="restricted_audit",
            )
            csg.seal_work(
                author_id=orchestrator_id,
                kind="branch",
                payload={"task_id": request.task_id, "model": model_name},
                branch="main",
                iteration=0,
                reason="Initialized CSG governance ledger on main",
            )

        tools_for_run = list(AGENT_TOOL_DECLARATIONS)
        if mcp_tools:
            tools_for_run.extend(mcp_tools)
        effective_system = SYSTEM_PROMPT + (f"\n\n{mcp_prompt_note}" if mcp_prompt_note else "")

        final_summary_text = ""
        task_status = "completed"
        error_category: str | None = None
        error_message: str | None = None

        user_prompt = self._build_initial_prompt(request)
        messages: list[dict[str, Any]] = [{"role": "user", "content": user_prompt}]

        try:
            repair_round = 0
            submitted = False
            last_nudge_iter = -5
            last_csg_nudge_iter = -5

            for iteration in range(1, cfg.agent.max_iterations + 1):
                if cancel_event is not None and cancel_event.is_set():
                    task_status = "timeout"
                    error_category = "cancelled_by_evaluator"
                    error_message = "Evaluator requested task cancellation."
                    break

                if time.monotonic() >= hard_deadline:
                    task_status = "timeout"
                    error_category = "wrapup_deadline_reached"
                    error_message = "Entering ordered wrap-up before hard task timeout."
                    await emit_log("wrap-up: approaching agent_timeout_sec, requesting final summary")
                    wrap_msg = await self._run_wrapup_summary(
                        model_client=model_client,
                        system_prompt=effective_system,
                        messages=messages,
                        written_files=written_files_seen,
                    )
                    if wrap_msg:
                        final_summary_text = wrap_msg
                    break

                if tracker.total_tokens >= cfg.agent.token_budget:
                    task_status = "completed"
                    error_category = "token_budget_exhausted"
                    error_message = f"Reached token budget ({cfg.agent.token_budget})."
                    break

                if tracker.tool_calls_total >= cfg.agent.max_tool_calls:
                    task_status = "completed"
                    error_category = "tool_call_budget_exhausted"
                    error_message = f"Reached tool call budget ({cfg.agent.max_tool_calls})."
                    break

                if csg is not None:
                    conatus_snap = csg.branch_conatus_status()
                    if (
                        conatus_snap.get("structure_broken")
                        and (iteration - last_csg_nudge_iter) >= 2
                    ):
                        last_csg_nudge_iter = iteration
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    f"[CSG CONATUS COOLDOWN on branch `{csg.active_branch}`] "
                                    "Repeated failures occurred on this branch. Use `csg_manage_work` "
                                    "(action=`create_branch`, e.g. `explore/alt_formulation`) to isolate "
                                    "a clean branch and revise your approach."
                                ),
                            }
                        )

                tracker.iterations = iteration
                t0 = time.monotonic()
                try:
                    turn = await model_client.generate_turn(
                        system_prompt=effective_system,
                        messages=messages,
                        tools=tools_for_run,
                        deadline_monotonic=hard_deadline,
                    )
                except ModelClientError as exc:
                    if "context_full" in str(exc).lower() and self._compact_messages(messages):
                        await emit_log("context: compacted older tool outputs after context_full")
                        turn = await model_client.generate_turn(
                            system_prompt=effective_system,
                            messages=messages,
                            tools=tools_for_run,
                            deadline_monotonic=hard_deadline,
                        )
                    else:
                        raise

                tracker.record_llm_call(
                    latency_sec=time.monotonic() - t0,
                    prompt_tokens=turn.prompt_tokens,
                    completion_tokens=turn.completion_tokens,
                    iteration=iteration,
                )
                if on_usage is not None:
                    with contextlib.suppress(Exception):
                        await on_usage(
                            model_name,
                            turn.prompt_tokens,
                            turn.completion_tokens,
                            turn.cache_read_tokens,
                        )

                if turn.prompt_tokens > cfg.model.compact_at_tokens:
                    self._compact_messages(messages)

                messages.append(turn.assistant_message)
                if turn.assistant_text:
                    final_summary_text = turn.assistant_text
                    if on_progress_summary is not None:
                        on_progress_summary(final_summary_text)

                if not turn.tool_calls:
                    for p in written_files_seen:
                        if p not in declared_deliverables:
                            declared_deliverables.append(p)
                    report = await self._run_verification_pass(
                        cfg=cfg,
                        backend=backend,
                        deliverable_paths=declared_deliverables,
                        accumulated_evidence=evidence_records,
                        tracker=tracker,
                        repair_round=repair_round,
                    )
                    if (
                        cfg.verification.enabled
                        and report.overall_status == VerificationStatus.REFUTED
                        and repair_round < cfg.verification.max_repair_rounds
                    ):
                        repair_round += 1
                        if csg is not None:
                            csg.seal_work(
                                author_id=verifier_id,
                                kind="verification",
                                payload={"counts": report.counts, "reason": report.gate_reason},
                                iteration=iteration,
                                force_reject=True,
                                reason=f"Verification pass refuted: {report.gate_reason}",
                                metadata={"access_level": "restricted_audit"},
                            )
                            csg.create_branch(
                                f"repair/r{repair_round}",
                                author_id=orchestrator_id,
                                iteration=iteration,
                                reason=f"Isolated branch for repair round {repair_round}",
                            )
                        messages.append(
                            {
                                "role": "user",
                                "content": self._format_repair_feedback(report, repair_ctrl),
                            }
                        )
                        continue
                    if csg is not None and report.overall_status == VerificationStatus.VERIFIED:
                        self._seal_verified_committee_quorum(
                            csg=csg,
                            solver_id=solver_id,
                            verifier_id=verifier_id,
                            deliverable_paths=declared_deliverables,
                            report=report,
                            iteration=iteration,
                        )
                    break

                anomaly_flagged = False
                for tc in turn.tool_calls:
                    if time.monotonic() >= hard_deadline or (
                        cancel_event is not None and cancel_event.is_set()
                    ):
                        task_status = "timeout"
                        error_category = "deadline_reached"
                        error_message = "Deadline reached during tool execution loop."
                        break

                    tool_result, new_evidence, submit_payload, ok_flag = await self._execute_tool(
                        tc=tc,
                        cfg=cfg,
                        backend=backend,
                        tracker=tracker,
                        step_plan=step_plan,
                        checkpoint=checkpoint,
                        accumulated_evidence=evidence_records,
                        csg=csg,
                        solver_id=solver_id,
                        verifier_id=verifier_id,
                        iteration=iteration,
                        mcp_caller=mcp_caller,
                        mcp_finder=mcp_finder,
                    )
                    if tc.name == "write_file" and ok_flag:
                        written_path = str(tc.arguments.get("path") or "")
                        if written_path and written_path not in written_files_seen:
                            written_files_seen.append(written_path)

                    evidence_records.extend(new_evidence)
                    if error_detector.add(ok_flag):
                        anomaly_flagged = True

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": tc.name,
                            "content": json.dumps(tool_result, ensure_ascii=False, default=str)[
                                :30_000
                            ],
                        }
                    )

                    if submit_payload is not None:
                        final_summary_text = submit_payload["summary"]
                        if on_progress_summary is not None:
                            on_progress_summary(final_summary_text)
                        for p in submit_payload["deliverable_paths"]:
                            if p not in declared_deliverables:
                                declared_deliverables.append(p)
                        report = await self._run_verification_pass(
                            cfg=cfg,
                            backend=backend,
                            deliverable_paths=declared_deliverables,
                            accumulated_evidence=evidence_records,
                            tracker=tracker,
                            repair_round=repair_round,
                        )
                        if (
                            cfg.verification.enabled
                            and report.overall_status == VerificationStatus.REFUTED
                            and repair_round < cfg.verification.max_repair_rounds
                        ):
                            repair_round += 1
                            if csg is not None:
                                csg.seal_work(
                                    author_id=verifier_id,
                                    kind="verification",
                                    payload={"counts": report.counts, "reason": report.gate_reason},
                                    iteration=iteration,
                                    force_reject=True,
                                    reason=f"Verification pass refuted: {report.gate_reason}",
                                    metadata={"access_level": "restricted_audit"},
                                )
                                csg.create_branch(
                                    f"repair/r{repair_round}",
                                    author_id=orchestrator_id,
                                    iteration=iteration,
                                    reason=f"Isolated branch for repair round {repair_round}",
                                )
                            messages.append(
                                {
                                    "role": "user",
                                    "content": self._format_repair_feedback(report, repair_ctrl),
                                }
                            )
                        else:
                            if csg is not None and report.overall_status == VerificationStatus.VERIFIED:
                                self._seal_verified_committee_quorum(
                                    csg=csg,
                                    solver_id=solver_id,
                                    verifier_id=verifier_id,
                                    deliverable_paths=declared_deliverables,
                                    report=report,
                                    iteration=iteration,
                                )
                            if (
                                cfg.agent.enable_verified_checkpoints
                                and report.overall_status == VerificationStatus.VERIFIED
                            ):
                                checkpoint.save(
                                    {
                                        "task_id": request.task_id,
                                        "summary": final_summary_text,
                                        "deliverables": declared_deliverables,
                                        "counts": report.counts,
                                    },
                                    verified_by=report.gate_reason,
                                )
                            submitted = True

                if (
                    cfg.agent.enable_observability_nudges
                    and not submitted
                    and (anomaly_flagged or tracker.observer.regime in ("CONFLICTO", "INSUFICIENTE"))
                    and (iteration - last_nudge_iter) >= 3
                ):
                    last_nudge_iter = iteration
                    error_detector.reset()
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"[DIAGNOSTIC OBSERVER REGIME={tracker.observer.regime}] "
                                "Recent tool/verification steps show elevated failure or conflict. "
                                "Re-read workspace files/errors carefully, verify SI units and "
                                "bounds via `eval_exact_interval`, and adjust approach."
                            ),
                        }
                    )

                if task_status == "timeout" or submitted:
                    break

        except ModelClientError as exc:
            task_status = "failed"
            error_category = "model_client_error"
            error_message = str(exc)
            await emit_log(f"error: {error_message[:500]}")
        except Exception as exc:
            task_status = "failed"
            error_category = "unhandled_harness_error"
            error_message = f"{type(exc).__name__}: {exc}"
            await emit_log(f"error: {error_message[:500]}")
        finally:
            await model_client.close()

        for p in written_files_seen:
            if p not in declared_deliverables:
                declared_deliverables.append(p)

        final_report = await self._run_verification_pass(
            cfg=cfg,
            backend=backend,
            deliverable_paths=declared_deliverables,
            accumulated_evidence=evidence_records,
            tracker=tracker,
            repair_round=0,
        )
        deliverables_manifest = await self._collect_deliverables_manifest(
            backend, declared_deliverables
        )

        if not final_summary_text:
            files_note = (
                " Files written: " + ", ".join(declared_deliverables)
                if declared_deliverables
                else ""
            )
            final_summary_text = (
                (error_message or f"Task finished with status={task_status}, verification={final_report.overall_status.value}.")
                + files_note
            )

        csg_summary: dict[str, Any] | None = None
        if csg is not None:
            csg_summary = csg.verify_chain()
            tracker.record_event("csg_finalized", csg_summary)

        summary = tracker.finalize(
            status=task_status,
            verification_status=final_report.overall_status.value,
            counts=final_report.counts,
            error_category=error_category,
            error_message=error_message,
        )
        if cfg.telemetry.enabled:
            cert_paths = [
                (backend.workspace_root / p.lstrip("/")) if not Path(p).is_absolute() else Path(p)
                for p in declared_deliverables
            ]
            cert = build_verification_certificate(
                run_id=self.run_id,
                task_id=request.task_id,
                report=final_report,
                deliverable_paths=cert_paths,
            )
            if csg_summary is not None:
                cert["csg_governance"] = csg_summary
            cert_file = Path(cfg.telemetry.artifacts_dir) / self.run_id / f"{safe_task}.certificate.json"
            _atomic_write_text(cert_file, json.dumps(cert, indent=2, ensure_ascii=False))
        await emit_log(
            f"done status={task_status} verification={final_report.overall_status.value} deliverables={len(declared_deliverables)}"
        )
        return HarnessResult(
            task_id=request.task_id,
            run_id=self.run_id,
            status=task_status,
            summary=final_summary_text,
            verification_report=final_report,
            deliverables=deliverables_manifest,
            telemetry=summary,
            error_category=error_category,
            error_message=error_message,
        )

    async def _run_wrapup_summary(
        self,
        *,
        model_client: ModelClient,
        system_prompt: str,
        messages: list[dict[str, Any]],
        written_files: list[str],
    ) -> str:
        """Ask the model for a final tool-free technical summary during wrap-up."""
        try:
            wrap_messages = [
                *messages,
                {
                    "role": "user",
                    "content": (
                        "Time budget is almost exhausted. Stop calling tools now and provide a "
                        "concise, accurate final summary of what deliverables were produced "
                        f"(paths: {written_files or ['none recorded']}) and the key verified results."
                    ),
                },
            ]
            turn = await model_client.generate_turn(
                system_prompt=system_prompt,
                messages=wrap_messages,
                tools=[],
                tool_choice="none",
                deadline_monotonic=time.monotonic() + 45.0,
            )
            return turn.assistant_text
        except Exception:
            return ""

    @staticmethod
    def _seal_verified_committee_quorum(
        *,
        csg: CSGWorkLedger,
        solver_id: str,
        verifier_id: str,
        deliverable_paths: list[str],
        report: VerificationReport,
        iteration: int,
    ) -> None:
        active = csg.active_branch
        if active != "main":
            csg.promote_branch(
                source_branch=active,
                target_branch="main",
                proposer_id=solver_id,
                reviewer_id=verifier_id,
                iteration=iteration,
                verification_passed=True,
            )
        else:
            commit_seal = csg.seal_work(
                author_id=solver_id,
                kind="commit",
                payload={"deliverable_paths": deliverable_paths, "counts": report.counts},
                branch="main",
                iteration=iteration,
                reason="Verified submission candidate",
            )
            if commit_seal.accepted:
                csg.approve_by_committee(
                    event_id=commit_seal.event_id,
                    reviewer_id=verifier_id,
                    approved=True,
                    note=report.gate_reason,
                )

    def _build_initial_prompt(self, request: TaskRequest) -> str:
        deliverables_block = (
            "\n".join(f"- {p}" for p in request.expected_deliverables)
            if request.expected_deliverables
            else "- (Determine exact output paths from task instructions)"
        )
        return (
            f"TASK ID: {request.task_id}\n"
            f"WORKDIR: {request.workspace_dir or '/app'}\n\n"
            f"EXPECTED DELIVERABLES:\n{deliverables_block}\n\n"
            f"PROBLEM STATEMENT:\n{request.prompt}\n"
        )

    async def _execute_tool(
        self,
        *,
        tc: ToolCallRequest,
        cfg: HarnessConfig,
        backend: EnvironmentBackend,
        tracker: TaskTelemetryTracker,
        step_plan: StepPlan,
        checkpoint: VerifiedCheckpoint,
        accumulated_evidence: list[EvidenceRecord],
        csg: CSGWorkLedger | None = None,
        solver_id: str = "model:default",
        verifier_id: str = "verifier:evidence_gate",
        iteration: int = 0,
        mcp_caller: Callable[[str, dict[str, Any]], Awaitable[str]] | None = None,
        mcp_finder: Callable[[str], str] | None = None,
    ) -> tuple[dict[str, Any], list[EvidenceRecord], dict[str, Any] | None, bool]:
        t0 = time.monotonic()
        new_evidence: list[EvidenceRecord] = []
        submit_payload: dict[str, Any] | None = None
        success = True
        err_str: str | None = None
        result: dict[str, Any]

        try:
            args = tc.arguments
            if tc.name == "list_dir":
                entries = await backend.list_dir(str(args.get("path") or "."))
                result = {"entries": entries}

            elif tc.name == "read_file":
                path = str(args["path"])
                encoding = str(args.get("encoding") or "utf-8")
                raw = await backend.read_file_bytes(path, max_bytes=cfg.agent.max_file_read_bytes)
                if encoding == "base64":
                    result = {
                        "path": path,
                        "encoding": "base64",
                        "byte_size": len(raw),
                        "content_b64": base64.b64encode(raw).decode("ascii"),
                    }
                elif b"\x00" in raw[:8192]:
                    result = {
                        "path": path,
                        "byte_size": len(raw),
                        "binary": True,
                        "note": "Binary file; inspect with run_command (python3, unzip -l, etc.).",
                    }
                else:
                    text = raw.decode("utf-8", errors="replace")
                    lines = text.splitlines()
                    start = int(args.get("start_line") or 1)
                    end = int(args.get("end_line") or len(lines))
                    sliced = "\n".join(lines[max(0, start - 1) : end])
                    result = {
                        "path": path,
                        "total_lines": len(lines),
                        "start_line": start,
                        "end_line": min(end, len(lines)),
                        "content": sliced,
                    }

            elif tc.name == "write_file":
                path = str(args["path"])
                encoding = str(args.get("encoding") or "utf-8")
                append = bool(args.get("append", False))
                content = str(args["content"])
                raw = (
                    base64.b64decode(content, validate=True)
                    if encoding == "base64"
                    else content.encode("utf-8")
                )
                written = await backend.write_file_bytes(path, raw, append=append)
                result = {"path": path, "bytes_written": written, "status": "ok"}
                if csg is not None:
                    seal = csg.seal_work(
                        author_id=solver_id,
                        kind="commit",
                        payload={
                            "tool": "write_file",
                            "path": path,
                            "bytes": written,
                            "sha256": hashlib.sha256(raw).hexdigest(),
                        },
                        iteration=iteration,
                        reason=f"Wrote file {path}",
                        metadata={"access_level": "branch_scoped"},
                    )
                    result["csg_seal"] = {
                        "event_id": seal.event_id,
                        "branch": seal.branch,
                        "version": seal.version,
                        "accepted": seal.accepted,
                    }

            elif tc.name == "run_command":
                cmd = str(args["command"])
                allowed, policy_reason = CommandSafetyGate.check(
                    cmd, allow_external_network=cfg.agent.allow_external_network
                )
                if not allowed:
                    success = False
                    err_str = policy_reason
                    result = {"exit_code": -2, "blocked_by_policy": True, "error": policy_reason}
                else:
                    cmd_timeout = min(
                        int(args.get("timeout_sec") or cfg.agent.command_timeout_sec),
                        600,
                    )
                    result = await backend.run_command(cmd, timeout_sec=cmd_timeout)
                    if result.get("exit_code", 0) != 0 or result.get("timed_out"):
                        success = False
                        err_str = f"exit_code={result.get('exit_code')}"

            elif tc.name == "eval_exact_interval":
                expr = str(args["expression"])
                variables = dict(args.get("variables") or {})
                digits = int(args.get("digits") or 30)
                iv = evaluate_exact_interval_expr(expr, variables=variables, digits=digits)
                result = iv.to_dict()

            elif tc.name == "exhaustive_check":
                rec = verify_exhaustive_expression(
                    check_id=str(args["check_id"]),
                    target=str(args["target"]),
                    domains={str(k): list(v) for k, v in dict(args["domains"]).items()},
                    condition_expr=str(args["condition_expr"]),
                )
                if rec.status == VerificationStatus.REFUTED:
                    success = False
                    err_str = "exhaustive_check_refuted"
                new_evidence.append(rec)
                result = rec.to_dict()
                if csg is not None:
                    v_seal = csg.seal_work(
                        author_id=verifier_id,
                        kind="verification",
                        payload=result,
                        iteration=iteration,
                        force_reject=(rec.status == VerificationStatus.REFUTED),
                        reason=rec.summary,
                        metadata={
                            "access_level": (
                                "restricted_audit"
                                if rec.status == VerificationStatus.REFUTED
                                else "branch_scoped"
                            )
                        },
                    )
                    result["csg_seal"] = {
                        "event_id": v_seal.event_id,
                        "branch": v_seal.branch,
                        "version": v_seal.version,
                        "accepted": v_seal.accepted,
                    }

            elif tc.name == "verify_calculation":
                check_id = str(args["check_id"])
                target = str(args["target"])
                records: list[EvidenceRecord] = []

                if script := args.get("python_script"):
                    if isinstance(backend, LocalWorkspaceBackend):
                        records.append(
                            verify_python_verification_script(
                                str(script),
                                cwd=backend.workspace_root,
                                timeout_sec=30,
                                check_id=f"{check_id}:script",
                            )
                        )
                    else:
                        # Execute inside the remote task container so workspace files are visible.
                        marker = f"__PLE_VERIF_{uuid.uuid4().hex[:8]}__"
                        remote_cmd = f"python3 - <<'{marker}'\n{script}\n{marker}"
                        exec_res = await backend.run_command(remote_cmd, timeout_sec=60)
                        ec = int(exec_res.get("exit_code", -1))
                        status = (
                            VerificationStatus.VERIFIED if ec == 0 else VerificationStatus.REFUTED
                        )
                        records.append(
                            EvidenceRecord(
                                check_id=f"{check_id}:script",
                                category="python_verification_script",
                                status=status,
                                target=target,
                                origin=EvidenceOrigin.SUBPROCESS_VERIFIER,
                                exit_code=ec,
                                summary=(
                                    "Remote verification script exited with code 0."
                                    if ec == 0
                                    else f"Remote verification script failed (exit={ec})."
                                ),
                                details={"stdout": str(exec_res.get("stdout") or "")[-2000:]},
                            )
                        )
                if (
                    args.get("lhs_unit")
                    and args.get("rhs_unit")
                    and cfg.verification.run_dimensional_checks
                ):
                    records.append(
                        verify_dimensional_consistency(
                            check_id=f"{check_id}:dims",
                            target=target,
                            lhs_expr=str(args["lhs_unit"]),
                            rhs_expr=str(args["rhs_unit"]),
                        )
                    )
                if args.get("exact_interval_expr") and cfg.verification.enable_exact_intervals:
                    allowed = None
                    if args.get("allowed_min") is not None and args.get("allowed_max") is not None:
                        allowed = (args["allowed_min"], args["allowed_max"])
                    records.append(
                        verify_interval_containment(
                            check_id=f"{check_id}:interval",
                            target=target,
                            expr=str(args["exact_interval_expr"]),
                            variables=dict(args.get("variables") or {}),
                            claimed_value=args.get("actual_value"),
                            allowed_interval=allowed,
                        )
                    )
                if "actual_value" in args and args["actual_value"] is not None:
                    records.append(
                        verify_numeric_tolerance(
                            check_id=f"{check_id}:numeric",
                            target=target,
                            actual=float(args["actual_value"]),
                            expected=(
                                float(args["expected_value"])
                                if args.get("expected_value") is not None
                                else None
                            ),
                            rel_tol=float(args.get("rel_tol") or 1e-3),
                            min_value=(
                                float(args["min_value"])
                                if args.get("min_value") is not None
                                else None
                            ),
                            max_value=(
                                float(args["max_value"])
                                if args.get("max_value") is not None
                                else None
                            ),
                        )
                    )
                if not records:
                    records.append(
                        EvidenceRecord(
                            check_id=check_id,
                            category="calculation_check",
                            status=VerificationStatus.INCONCLUSIVE,
                            target=target,
                            summary="No executable check parameters supplied.",
                        )
                    )
                has_refuted = any(r.status == VerificationStatus.REFUTED for r in records)
                if has_refuted:
                    success = False
                    err_str = "verification_refuted"
                new_evidence.extend(records)
                result = {"records": [r.to_dict() for r in records]}
                if csg is not None:
                    v_seal = csg.seal_work(
                        author_id=verifier_id,
                        kind="verification",
                        payload={"check_id": check_id, "target": target, "refuted": has_refuted},
                        iteration=iteration,
                        force_reject=has_refuted,
                        reason="verification_refuted" if has_refuted else f"verified:{check_id}",
                        metadata={
                            "access_level": "restricted_audit" if has_refuted else "branch_scoped"
                        },
                    )
                    result["csg_conatus"] = csg.branch_conatus_status()
                    result["csg_seal"] = {
                        "event_id": v_seal.event_id,
                        "branch": v_seal.branch,
                        "version": v_seal.version,
                        "accepted": v_seal.accepted,
                    }

            elif tc.name == "update_step_plan":
                updated = step_plan.update(
                    list(args.get("steps") or []),
                    reason=str(args.get("reason") or ""),
                )
                result = {"steps": updated, "revisions": len(step_plan.log)}

            elif tc.name == "save_verified_checkpoint":
                if not cfg.agent.enable_verified_checkpoints:
                    result = {"saved": False, "reason": "Checkpoints disabled in config."}
                else:
                    recent_refuted = [
                        r for r in accumulated_evidence if r.status == VerificationStatus.REFUTED
                    ]
                    verified_ids = [
                        r.check_id for r in accumulated_evidence if r.status == VerificationStatus.VERIFIED
                    ]
                    if recent_refuted or not verified_ids:
                        success = False
                        err_str = "checkpoint_requires_verified_evidence"
                        result = {
                            "saved": False,
                            "reason": "Cannot checkpoint while checks are refuted or zero verified checks exist.",
                        }
                    else:
                        saved = checkpoint.save(
                            {
                                "summary": str(args.get("summary") or ""),
                                "deliverable_paths": list(args.get("deliverable_paths") or []),
                                "metrics": dict(args.get("metrics") or {}),
                            },
                            verified_by=",".join(verified_ids[-5:]),
                        )
                        result = {"saved": True, "checksum8": saved["checksum8"]}

            elif tc.name == "csg_manage_work":
                if csg is None:
                    result = {"enabled": False, "reason": "CSG governance disabled in config."}
                else:
                    action = str(args.get("action") or "")
                    branch_name = str(args.get("branch_name") or "").strip()
                    if action == "create_branch":
                        seal = csg.create_branch(
                            branch_name or f"explore/iter_{iteration}",
                            author_id=solver_id,
                            from_branch=args.get("from_branch"),
                            iteration=iteration,
                            reason=str(args.get("reason") or ""),
                        )
                        result = {
                            "active_branch": csg.active_branch,
                            "event_id": seal.event_id,
                            "version": seal.version,
                            "accepted": seal.accepted,
                        }
                    elif action == "checkout_branch":
                        active = csg.checkout_branch(branch_name)
                        result = {
                            "active_branch": active,
                            "conatus": csg.branch_conatus_status(active),
                        }
                    elif action == "commit":
                        seal = csg.seal_work(
                            author_id=solver_id,
                            kind="commit",
                            payload={
                                "summary": str(args.get("summary") or ""),
                                "deliverable_paths": list(args.get("deliverable_paths") or []),
                            },
                            branch=branch_name or None,
                            iteration=iteration,
                            reason=str(args.get("reason") or args.get("summary") or "solver_commit"),
                        )
                        if not seal.accepted:
                            success = False
                            err_str = seal.reason
                        result = {
                            "event_id": seal.event_id,
                            "branch": seal.branch,
                            "version": seal.version,
                            "accepted": seal.accepted,
                            "reason": seal.reason,
                            "conatus": csg.branch_conatus_status(seal.branch),
                        }
                    elif action == "promote_branch":
                        source = branch_name or csg.active_branch
                        recent_refuted = any(
                            r.status == VerificationStatus.REFUTED for r in accumulated_evidence
                        )
                        has_verified = any(
                            r.status == VerificationStatus.VERIFIED for r in accumulated_evidence
                        )
                        seal = csg.promote_branch(
                            source_branch=source,
                            target_branch="main",
                            proposer_id=solver_id,
                            reviewer_id=verifier_id,
                            iteration=iteration,
                            verification_passed=(has_verified and not recent_refuted),
                        )
                        if not seal.accepted:
                            success = False
                            err_str = seal.reason
                        result = {
                            "event_id": seal.event_id,
                            "promoted": seal.accepted,
                            "reason": seal.reason,
                            "committee_approvals": seal.committee_approvals,
                        }
                    elif action == "read_records":
                        result = csg.read_records(
                            requester_id=solver_id,
                            branch=branch_name or None,
                            limit=int(args.get("limit") or 25),
                        )
                    elif action == "verify_chain":
                        result = csg.verify_chain()
                    else:
                        success = False
                        err_str = f"Unknown CSG action: {action}"
                        result = {"error": err_str}

            elif tc.name == "mcp_find" and mcp_finder is not None:
                result = {"matches": mcp_finder(str(args.get("query") or ""))}

            elif tc.name == "mcp_call" and mcp_caller is not None:
                tool_name = str(args.get("tool") or "")
                tool_args = dict(args.get("arguments") or {})
                out = await mcp_caller(tool_name, tool_args)
                result = {"output": out}
                if out.startswith("error:"):
                    success = False
                    err_str = out[:200]

            elif tc.name == "submit_final_answer":
                summary = str(args.get("summary") or "")
                paths = [str(p) for p in (args.get("deliverable_paths") or [])]
                submit_payload = {"summary": summary, "deliverable_paths": paths}
                result = {"accepted_for_verification": True, "deliverable_paths": paths}

            elif mcp_caller is not None and "__" in tc.name:
                out = await mcp_caller(tc.name, dict(args))
                result = {"output": out}
                if out.startswith("error:"):
                    success = False
                    err_str = out[:200]

            else:
                success = False
                err_str = f"Unknown tool: {tc.name}"
                result = {"error": err_str}

        except Exception as exc:
            success = False
            err_str = f"{type(exc).__name__}: {exc}"
            result = {"error": err_str}

        tracker.record_tool_call(
            tool_name=tc.name,
            latency_sec=time.monotonic() - t0,
            success=success,
            error=err_str,
        )
        return result, new_evidence, submit_payload, success

    async def _run_verification_pass(
        self,
        *,
        cfg: HarnessConfig,
        backend: EnvironmentBackend,
        deliverable_paths: list[str],
        accumulated_evidence: list[EvidenceRecord],
        tracker: TaskTelemetryTracker,
        repair_round: int,
    ) -> VerificationReport:
        t0 = time.monotonic()
        if not cfg.verification.enabled:
            report = VerificationReport(
                overall_status=VerificationStatus.INCONCLUSIVE,
                evidence=list(accumulated_evidence),
                counts={"verified": 0, "refuted": 0, "inconclusive": 1},
                gate_reason="Verification disabled in ablation config.",
            )
            tracker.record_verification(
                latency_sec=time.monotonic() - t0,
                overall_status=report.overall_status.value,
                counts=report.counts,
                repair_round=repair_round,
            )
            return report

        records = list(accumulated_evidence)
        for path_str in deliverable_paths:
            if isinstance(backend, TaskBridgeBackend):
                cpath = backend.resolve_container_path(path_str)
                local_target = backend._mirror_path(cpath)
                with contextlib.suppress(Exception):
                    await backend.read_file_bytes(path_str, max_bytes=cfg.agent.max_file_read_bytes)
            else:
                local_target = (
                    (backend.workspace_root / path_str.lstrip("/"))
                    if not Path(path_str).is_absolute()
                    else Path(path_str)
                )
            records.extend(verify_deliverable_file(local_target))

        report = EvidenceGate.evaluate(
            records,
            require_evidence_gate=cfg.verification.require_evidence_gate,
        )
        tracker.record_verification(
            latency_sec=time.monotonic() - t0,
            overall_status=report.overall_status.value,
            counts=report.counts,
            repair_round=repair_round,
        )
        return report

    def _format_repair_feedback(
        self,
        report: VerificationReport,
        repair_ctrl: AdaptiveRepairController,
    ) -> str:
        refuted = [r for r in report.evidence if r.status == VerificationStatus.REFUTED]
        lines = [
            "VERIFICATION GATE REFUTED SUBMISSION. Fix these deterministic failures before resubmitting:"
        ]
        for rec in refuted[:12]:
            repair_ctrl.record_outcome(rec.check_id, passed=False, failure_detail=rec.summary)
            stall_note = " [STALLED — change strategy!]" if repair_ctrl.is_stalled(rec.check_id) else ""
            lines.append(f"- [{rec.check_id}] {rec.target}: {rec.summary}{stall_note}")
        return "\n".join(lines)

    async def _collect_deliverables_manifest(
        self,
        backend: EnvironmentBackend,
        deliverable_paths: list[str],
    ) -> list[dict[str, Any]]:
        manifest: list[dict[str, Any]] = []
        for p in deliverable_paths:
            try:
                raw = await backend.read_file_bytes(p, max_bytes=10_000_000)
                manifest.append(
                    {
                        "path": p,
                        "exists": True,
                        "byte_size": len(raw),
                        "sha256": hashlib.sha256(raw).hexdigest(),
                    }
                )
            except Exception as exc:
                manifest.append({"path": p, "exists": False, "error": str(exc)})
        return manifest
