"""Core orchestrator for the PLE Agent Harness.

Responsibilities & adapted Apache-2.0 capabilities:
1. Load & validate reproducible configuration (`submission.yaml` + env + ablations).
2. Abstract task environment operations (`LocalWorkspaceBackend` and
   `WebSocketToolBackend` for base64 file I/O and bounded command execution).
3. Query the configured model (`google-cloud/...` via evaluator proxy,
   Google GenAI REST, or OpenAI-compatible API) without hardcoded secrets.
4. Execute a bounded reasoning -> tool-use -> independent verification ->
   bounded self-healing loop governed by `verifiers.EvidenceGate`.
5. Include long-horizon resilience tools adapted from `Google-Q-cvcc` (Apache-2.0)
   and `RR-PF` (Apache-2.0):
   - `VerifiedCheckpoint`: atomic `fsync` + `os.replace` snapshots of verified progress.
   - `ErrorRateDetector` & `AdaptiveRepairController`: sliding-window error/stall guard.
   - `StepPlan`: auditable, dynamically reprogrammable engineering step plan.
   - `eval_exact_interval`: certified rational & interval arithmetic tool.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import signal
import tempfile
import time
import uuid
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import yaml
from pydantic import BaseModel, Field

from csg_ledger import CSGWorkLedger, ConatusPolicy
from telemetry import TaskTelemetrySummary, TaskTelemetryTracker
from verifiers import (
    EvidenceGate,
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
# Configuration Models (Ablation-ready)
# ------------------------------------------------------------------------------


class SubmissionMetaConfig(BaseModel):
    name: str = "ple-evidence-harness"
    version: str = "0.2.0"
    license: str = "MIT"
    ablation_tag: str = "baseline_evidence_gate"


class ServerConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8080
    max_concurrent_tasks: int = Field(default=8, ge=1, le=8)
    queue_excess_tasks: bool = True
    max_message_bytes: int = 33_554_432
    startup_timeout_sec: int = 120


class ModelConfig(BaseModel):
    model_api: str = "google-cloud/gemini-2.5-pro"
    provider: str = "evaluator_proxy"  # evaluator_proxy | openai_compatible | google_genai
    api_base_env: str = "MODEL_API_BASE"
    api_key_env: str = "MODEL_API_KEY"
    temperature: float = 0.1
    max_output_tokens: int = 8192
    request_timeout_sec: int = 180
    max_retries: int = 4
    cost_per_1m_input_usd: float = 1.25
    cost_per_1m_output_usd: float = 10.0


class AgentConfig(BaseModel):
    max_iterations: int = Field(default=48, ge=1)
    max_tool_calls: int = Field(default=120, ge=1)
    token_budget: int = Field(default=600_000, ge=1000)
    task_timeout_sec: int = Field(default=21_600, ge=30)
    cleanup_margin_sec: int = Field(default=60, ge=5)
    allow_external_network: bool = False
    command_timeout_sec: int = Field(default=120, ge=5)
    max_command_output_chars: int = 16_000
    max_file_read_bytes: int = 2_097_152
    # Resilience & self-healing ablation levers:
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
    artifacts_dir: str = "artifacts/telemetry"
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


def load_harness_config(config_path: Path | None = None) -> HarnessConfig:
    """Load `submission.yaml` and apply reproducible environment overrides."""
    path = config_path or Path(os.environ.get("PLE_CONFIG_PATH", "submission.yaml"))
    raw: dict[str, Any] = {}
    if path.exists():
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            raw = loaded

    cfg = HarnessConfig.model_validate(raw)

    if env_port := os.environ.get("PORT"):
        cfg.server.port = int(env_port)
    if env_model := os.environ.get("PLE_MODEL_API"):
        cfg.model.model_api = env_model
    if env_provider := os.environ.get("PLE_MODEL_PROVIDER"):
        cfg.model.provider = env_provider
    if env_ablation := os.environ.get("PLE_ABLATION_TAG"):
        cfg.submission.ablation_tag = env_ablation
    if env_verify := os.environ.get("PLE_VERIFICATION_ENABLED"):
        cfg.verification.enabled = env_verify.lower() in ("1", "true", "yes")
    if env_gate := os.environ.get("PLE_EVIDENCE_GATE"):
        cfg.verification.require_evidence_gate = env_gate.lower() in ("1", "true", "yes")
    if env_obs := os.environ.get("PLE_OBSERVABILITY_NUDGES"):
        cfg.agent.enable_observability_nudges = env_obs.lower() in ("1", "true", "yes")
    if env_ckpt := os.environ.get("PLE_VERIFIED_CHECKPOINTS"):
        cfg.agent.enable_verified_checkpoints = env_ckpt.lower() in ("1", "true", "yes")
    if env_iters := os.environ.get("PLE_MAX_ITERATIONS"):
        cfg.agent.max_iterations = int(env_iters)
    if env_budget := os.environ.get("PLE_TOKEN_BUDGET"):
        cfg.agent.token_budget = int(env_budget)
    if env_csg := os.environ.get("PLE_CSG_ENABLED"):
        cfg.csg.enabled = env_csg.lower() in ("1", "true", "yes")
    if env_comm := os.environ.get("PLE_CSG_COMMITTEE"):
        cfg.csg.require_committee_approval = env_comm.lower() in ("1", "true", "yes")

    return cfg


# ------------------------------------------------------------------------------
# Resilience Primitives (adapted from Google-Q-cvcc, Apache-2.0)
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
    """Atomic checkpoint of verified engineering state (`best.json` + bounded history).

    Adapted from `Google-Q-cvcc` (`checkpoint.py`, Apache-2.0): never persists
    unverified or refuted candidates.
    """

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

        # Bound history to MAX_HISTORY files.
        files = sorted(self.history_dir.glob("best-*.json"), key=lambda p: p.stat().st_mtime)
        for stale in files[: max(0, len(files) - self.MAX_HISTORY)]:
            try:
                stale.unlink()
            except OSError:
                pass
        return enriched


class ErrorRateDetector:
    """Sliding-window tool/command failure detector (from Google-Q-cvcc healing/detect.py)."""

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
    """Tracks repair/check stalls and prunes futile repair loops (Google-Q-cvcc search/adaptive.py)."""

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
    """Deterministic pre-execution policy gate adapted from Nexus `commandGate` & `arbitrate`.

    Prevents unauthorized external network calls (`allow_external_network=False`)
    and destructive container/root operations before wasting subprocess time.
    """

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
    """Auditable, dynamically reprogrammable engineering workflow (Google-Q-cvcc step_plan.py)."""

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
# Environment Backends (Local Container vs. WebSocket RPC Proxy)
# ------------------------------------------------------------------------------


class EnvironmentBackend(ABC):
    """Abstraction over local container execution and WS base64 tool RPC."""

    @property
    @abstractmethod
    def workspace_root(self) -> Path:
        """Local root directory (or scratch directory for remote WS mode)."""

    @abstractmethod
    async def read_file_bytes(self, path: str, *, max_bytes: int) -> bytes:
        """Read file bytes from the task environment."""

    @abstractmethod
    async def write_file_bytes(self, path: str, data: bytes) -> int:
        """Write file bytes into the task environment and return bytes written."""

    @abstractmethod
    async def list_dir(self, path: str = ".") -> list[dict[str, Any]]:
        """List directory entries."""

    @abstractmethod
    async def run_command(self, command: str, *, timeout_sec: int) -> dict[str, Any]:
        """Run a shell command in the task environment."""


class LocalWorkspaceBackend(EnvironmentBackend):
    """Executes file I/O and bounded subprocesses inside the isolated container."""

    def __init__(
        self,
        workspace_root: Path,
        *,
        max_output_chars: int = 16_000,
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
            raise ValueError(
                f"File {target} ({size} bytes) exceeds read cap ({max_bytes} bytes)."
            )
        return data

    async def write_file_bytes(self, path: str, data: bytes) -> int:
        target = self.resolve_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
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
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(), timeout=timeout_sec
            )
        except TimeoutError:
            timed_out = True
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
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


class WebSocketToolBackend(EnvironmentBackend):
    """Bridges tool calls to an external PLE evaluator over WebSocket JSON/base64 frames."""

    def __init__(
        self,
        *,
        local_scratch_dir: Path,
        rpc_sender: Any,
        rpc_timeout_sec: int = 120,
    ) -> None:
        self._scratch = local_scratch_dir.resolve()
        self._scratch.mkdir(parents=True, exist_ok=True)
        self._rpc_sender = rpc_sender
        self._rpc_timeout_sec = rpc_timeout_sec

    @property
    def workspace_root(self) -> Path:
        return self._scratch

    async def read_file_bytes(self, path: str, *, max_bytes: int) -> bytes:
        resp = await self._rpc_sender(
            "read_file", {"path": path, "encoding": "base64"}, timeout=self._rpc_timeout_sec
        )
        b64_data = resp.get("content_b64") or resp.get("content") or ""
        raw = base64.b64decode(b64_data, validate=True)
        if len(raw) > max_bytes:
            raise ValueError(f"Remote file {path} exceeds max_bytes={max_bytes}.")
        mirror = (self._scratch / path.lstrip("/")).resolve()
        mirror.parent.mkdir(parents=True, exist_ok=True)
        mirror.write_bytes(raw)
        return raw

    async def write_file_bytes(self, path: str, data: bytes) -> int:
        b64_data = base64.b64encode(data).decode("ascii")
        await self._rpc_sender(
            "write_file",
            {"path": path, "content_b64": b64_data, "encoding": "base64"},
            timeout=self._rpc_timeout_sec,
        )
        mirror = (self._scratch / path.lstrip("/")).resolve()
        mirror.parent.mkdir(parents=True, exist_ok=True)
        mirror.write_bytes(data)
        return len(data)

    async def list_dir(self, path: str = ".") -> list[dict[str, Any]]:
        resp = await self._rpc_sender(
            "list_dir", {"path": path}, timeout=self._rpc_timeout_sec
        )
        entries = resp.get("entries", [])
        return entries if isinstance(entries, list) else []

    async def run_command(self, command: str, *, timeout_sec: int) -> dict[str, Any]:
        resp = await self._rpc_sender(
            "exec",
            {"command": command, "timeout_sec": timeout_sec},
            timeout=timeout_sec + 10,
        )
        return {
            "exit_code": int(resp.get("exit_code", -1)),
            "timed_out": bool(resp.get("timed_out", False)),
            "stdout": str(resp.get("stdout", "")),
            "stderr": str(resp.get("stderr", "")),
        }


# ------------------------------------------------------------------------------
# Model Client (Evaluator Proxy / OpenAI-Compatible / Google GenAI REST)
# ------------------------------------------------------------------------------


@dataclass(slots=True)
class ToolCallRequest:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(slots=True)
class ModelTurn:
    assistant_text: str
    tool_calls: list[ToolCallRequest]
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str


class ModelClientError(RuntimeError):
    """Raised on unrecoverable model provider / proxy errors."""


class ModelClient:
    """Async HTTP client for sponsored PLE models and local ablation providers."""

    def __init__(
        self,
        config: ModelConfig,
        *,
        model_override: str | None = None,
        api_base_override: str | None = None,
    ) -> None:
        self.config = config
        self.model_api = model_override or config.model_api
        self.api_base = (
            api_base_override
            or os.environ.get(config.api_base_env, "").strip()
            or os.environ.get("OPENAI_BASE_URL", "").strip()
        )
        self.api_key = (
            os.environ.get(config.api_key_env, "").strip()
            or os.environ.get("GEMINI_API_KEY", "").strip()
            or os.environ.get("OPENAI_API_KEY", "").strip()
        )
        if not self.api_base:
            if config.provider == "google_genai":
                self.api_base = "https://generativelanguage.googleapis.com/v1beta"
            else:
                self.api_base = "http://127.0.0.1:4000/v1"

        self._client = httpx.AsyncClient(timeout=config.request_timeout_sec)

    async def close(self) -> None:
        await self._client.aclose()

    async def generate_turn(
        self,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ModelTurn:
        last_exc: Exception | None = None
        for attempt in range(self.config.max_retries + 1):
            try:
                if self.config.provider == "google_genai":
                    return await self._call_google_genai(system_prompt, messages, tools)
                return await self._call_openai_compatible(system_prompt, messages, tools)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                if status in (429, 500, 502, 503, 504):
                    last_exc = exc
                else:
                    raise ModelClientError(
                        f"Model API returned HTTP {status}: {exc.response.text[:600]}"
                    ) from exc

            if attempt < self.config.max_retries:
                await asyncio.sleep(min(2.0**attempt, 20.0))

        raise ModelClientError(f"Model request failed after retries: {last_exc}")

    async def _call_openai_compatible(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ModelTurn:
        url = f"{self.api_base.rstrip('/')}/chat/completions"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload: dict[str, Any] = {
            "model": self.model_api,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_output_tokens,
            "messages": [{"role": "system", "content": system_prompt}, *messages],
            "tools": [{"type": "function", "function": t} for t in tools],
            "tool_choice": "auto",
        }
        resp = await self._client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()

        choices = data.get("choices") or []
        if not choices:
            raise ModelClientError("Model response contained no choices.")

        choice = choices[0]
        msg = choice.get("message") or {}
        usage = data.get("usage") or {}
        parsed_calls: list[ToolCallRequest] = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments") or "{}"
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except json.JSONDecodeError:
                args = {"_raw_arguments": str(raw_args)}
            parsed_calls.append(
                ToolCallRequest(
                    id=str(tc.get("id") or f"call_{uuid.uuid4().hex[:8]}"),
                    name=str(fn.get("name") or ""),
                    arguments=args,
                )
            )

        return ModelTurn(
            assistant_text=str(msg.get("content") or ""),
            tool_calls=parsed_calls,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            finish_reason=str(choice.get("finish_reason") or "stop"),
        )

    async def _call_google_genai(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ModelTurn:
        model_name = self.model_api.removeprefix("google-cloud/").removeprefix("models/")
        url = f"{self.api_base.rstrip('/')}/models/{model_name}:generateContent"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key:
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
            "tools": [{"functionDeclarations": tools}],
            "generationConfig": {
                "temperature": self.config.temperature,
                "maxOutputTokens": self.config.max_output_tokens,
            },
        }
        resp = await self._client.post(url, headers=headers, json=payload)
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
        return ModelTurn(
            assistant_text="\n".join(text_chunks).strip(),
            tool_calls=parsed_calls,
            prompt_tokens=int(usage.get("promptTokenCount") or 0),
            completion_tokens=int(usage.get("candidatesTokenCount") or 0),
            finish_reason=str(cand.get("finishReason") or "STOP"),
        )


# ------------------------------------------------------------------------------
# Tool Schema & Agent Harness Orchestrator
# ------------------------------------------------------------------------------

AGENT_TOOL_DECLARATIONS: list[dict[str, Any]] = [
    {
        "name": "list_dir",
        "description": "List files and directories inside the task workspace.",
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
        "description": "Read a workspace file. Supports UTF-8 text slices or base64 for binary artifacts.",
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
        "description": "Write a deliverable or script file atomically. Supports utf-8 text or base64.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
                "encoding": {"type": "string", "enum": ["utf-8", "base64"]},
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "run_command",
        "description": "Execute a shell/Python/engineering script command in the isolated container.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "timeout_sec": {"type": "integer", "minimum": 1, "maximum": 1800},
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
            "parameter grid (e.g., load cases, discrete section IDs, boundary conditions). "
            "Returns exact failing counterexample if any case violates the condition."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "check_id": {"type": "string"},
                "target": {"type": "string"},
                "condition_expr": {"type": "string"},
                "domains": {
                    "type": "object",
                    "description": "Map of variable name to list of discrete values to sweep.",
                },
            },
            "required": ["check_id", "target", "condition_expr", "domains"],
        },
    },
    {
        "name": "verify_calculation",
        "description": (
            "Run deterministic verification (dimensional consistency, numeric bounds/tolerance, "
            "exact rational interval containment, or an isolated Python/SymPy script) and record formal evidence."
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
        "description": (
            "Atomically save an intermediate verified state/deliverable snapshot (`best.json`). "
            "Blocked if any active verification check is REFUTED."
        ),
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
                "deliverable_paths": {
                    "type": "array",
                    "items": {"type": "string"},
                },
            },
            "required": ["summary", "deliverable_paths"],
        },
    },
]


SYSTEM_PROMPT = """You are an autonomous physical-engineering solver operating inside a reproducible, resource-constrained Debian container (2 CPU, 4 GB RAM, offline evaluation environment).

Operating Discipline:
1. INSPECT FIRST: Use `list_dir` and `read_file` to examine all specs, spreadsheets, drawings, scripts, and exact required deliverable paths before making assumptions. Record your plan via `update_step_plan`.
2. BRANCH & AUTHORSHIP GOVERNANCE (CSG): Use `csg_manage_work` to isolate experimental formulations (`explore/...`) or repair iterations (`repair/...`), commit milestones, and read access-scoped work records. If `ConatusProtection` enters cooldown on a branch after repeated failures, switch to a new branch and revise your equations. Promotion to `main` requires committee quorum (`solver` + `verifier`).
3. FORMULATE & COMPUTE: Write explicit governing equations, boundary conditions, and SI units. Never do non-trivial math mentally—use `run_command` (Python/SymPy) and `eval_exact_interval` (exact rational + certified interval error propagation).
4. EVIDENCE GATE: Never claim a result or deliverable is verified without running deterministic checks (`verify_calculation`, `exhaustive_check`, and file/schema checks) confirming exit code 0, finite values, unit consistency, interval bounds, and exact target file paths.
5. CHECKPOINT & ADAPT: Save verified intermediate milestones with `save_verified_checkpoint`. If commands fail repeatedly, change approach instead of repeating failing actions.
6. FINALIZE CLEANLY: Call `submit_final_answer` with exact deliverable paths and a concise technical summary once verification succeeds.
"""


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

    async def run_task(
        self,
        request: TaskRequest,
        backend: EnvironmentBackend,
    ) -> HarnessResult:
        cfg = self._effective_config(request)
        model_api = request.model_api or cfg.model.model_api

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
                "input_file_count": len(request.input_files),
            },
        )

        # Materialize any base64 input files supplied in the WebSocket task payload.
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
        hard_deadline = time.monotonic() + max(15, timeout_budget - cfg.agent.cleanup_margin_sec)

        model_client = ModelClient(
            cfg.model,
            model_override=request.model_api,
            api_base_override=request.model_api_base,
        )
        evidence_records: list[EvidenceRecord] = []
        declared_deliverables: list[str] = list(request.expected_deliverables)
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

        solver_id = f"model:{model_api}"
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
                payload={
                    "task_id": request.task_id,
                    "model_api": model_api,
                    "ablation_tag": cfg.submission.ablation_tag,
                },
                branch="main",
                iteration=0,
                reason="Initialized CSG governance ledger on main",
            )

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
                if time.monotonic() >= hard_deadline:
                    task_status = "timeout"
                    error_category = "deadline_reached"
                    error_message = "Stopped cleanly at cleanup margin before hard task timeout."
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
                                    f"[CSG CONATUS COOLDOWN on branch `{csg.active_branch}` "
                                    f"({conatus_snap.get('remaining_cooldown_ms', 0)}ms remaining, "
                                    f"conatus={conatus_snap.get('conatus')})] "
                                    "Repeated failures occurred on this branch. Use `csg_manage_work` "
                                    "(action=`create_branch`, e.g. `explore/alt_formulation`) to isolate "
                                    "a clean branch and revise your equations before committing."
                                ),
                            }
                        )

                tracker.iterations = iteration
                t0 = time.monotonic()
                turn = await model_client.generate_turn(
                    system_prompt=SYSTEM_PROMPT,
                    messages=messages,
                    tools=AGENT_TOOL_DECLARATIONS,
                )
                tracker.record_llm_call(
                    latency_sec=time.monotonic() - t0,
                    prompt_tokens=turn.prompt_tokens,
                    completion_tokens=turn.completion_tokens,
                    iteration=iteration,
                )

                assistant_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": turn.assistant_text,
                }
                if turn.tool_calls:
                    assistant_msg["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                            },
                        }
                        for tc in turn.tool_calls
                    ]
                messages.append(assistant_msg)

                if not turn.tool_calls:
                    final_summary_text = turn.assistant_text or final_summary_text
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
                    if time.monotonic() >= hard_deadline:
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
                    )
                    evidence_records.extend(new_evidence)
                    if error_detector.add(ok_flag):
                        anomaly_flagged = True

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": tc.name,
                            "content": json.dumps(tool_result, ensure_ascii=False, default=str),
                        }
                    )

                    if submit_payload is not None:
                        final_summary_text = submit_payload["summary"]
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

                # Observability nudge: alert the agent without taking hard control away.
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
                                "Pause, re-read the workspace files/errors carefully, verify units "
                                "and equations via `eval_exact_interval`, and switch approach."
                            ),
                        }
                    )

                if task_status == "timeout" or submitted:
                    break

        except ModelClientError as exc:
            task_status = "failed"
            error_category = "model_client_error"
            error_message = str(exc)
        except Exception as exc:
            task_status = "failed"
            error_category = "unhandled_harness_error"
            error_message = f"{type(exc).__name__}: {exc}"
        finally:
            await model_client.close()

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
            final_summary_text = (
                error_message
                or f"Task finished with status={task_status}, verification={final_report.overall_status.value}."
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
        """Record second-role committee approval and promote verified branch to `main`."""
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
            f"WORKSPACE: {request.workspace_dir or '.'}\n\n"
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
                content = str(args["content"])
                raw = (
                    base64.b64decode(content, validate=True)
                    if encoding == "base64"
                    else content.encode("utf-8")
                )
                written = await backend.write_file_bytes(path, raw)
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
                        "reason": seal.reason,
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
                        cfg.agent.command_timeout_sec * 4,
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
                    records.append(
                        verify_python_verification_script(
                            str(script),
                            cwd=backend.workspace_root,
                            timeout_sec=30,
                            check_id=f"{check_id}:script",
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
                if (
                    args.get("exact_interval_expr")
                    and cfg.verification.enable_exact_intervals
                ):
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

            elif tc.name == "submit_final_answer":
                summary = str(args.get("summary") or "")
                paths = [str(p) for p in (args.get("deliverable_paths") or [])]
                submit_payload = {"summary": summary, "deliverable_paths": paths}
                result = {"accepted_for_verification": True, "deliverable_paths": paths}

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
            local_target = (
                (backend.workspace_root / path_str.lstrip("/"))
                if not Path(path_str).is_absolute()
                else Path(path_str)
            )
            if not local_target.exists() and isinstance(backend, WebSocketToolBackend):
                try:
                    await backend.read_file_bytes(path_str, max_bytes=cfg.agent.max_file_read_bytes)
                    local_target = backend.workspace_root / path_str.lstrip("/")
                except Exception:
                    pass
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
                raw = await backend.read_file_bytes(p, max_bytes=16_777_216)
                manifest.append(
                    {
                        "path": p,
                        "exists": True,
                        "byte_size": len(raw),
                        "content_b64": base64.b64encode(raw).decode("ascii"),
                    }
                )
            except Exception as exc:
                manifest.append({"path": p, "exists": False, "error": str(exc)})
        return manifest
