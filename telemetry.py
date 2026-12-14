"""Structured telemetry, observability membrane, homeostasis monitor, and
causal ablation analysis for the PLE Agent Harness.

Design & provenance:
- JSONL/JSON per-task and per-run telemetry for Kaggle Writeup curves.
- `ObservabilityMembrane`: adapted from `Google-Q-cvcc` (`observer.py`,
  Apache-2.0) — strictly `OBSERVE_ONLY`, derives execution regime
  (`ESTABLE`, `MODERADO`, `INESTABLE`, `CONFLICTO`, `INSUFICIENTE`, `RUIDOSO`)
  purely from observed tool/verification trials without altering hard vetoes.
- `ResourceHomeostasisMonitor`: adapted from `hbag-spmm` (`SOLARTEngine`,
  Apache-2.0) `TERM_U` + `CV` homeostasis tracking combined with Linux
  `/proc/meminfo` container pressure inspection (2 CPU / 4 GB RAM guard).
- `classify_ablation_causal_role` & `select_minimum_action`: adapted from
  `Google-Q-cvcc` (`causal.py`, Apache-2.0) for ablation writeup analysis.
"""

from __future__ import annotations

import json
import math
import os
import statistics
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp."""
    return datetime.now(timezone.utc).isoformat()


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(x)))


# ------------------------------------------------------------------------------
# Observability Membrane (adapted from Google-Q-cvcc observer.py, Apache-2.0)
# ------------------------------------------------------------------------------


class ObservabilityMembrane:
    """Purely data-driven `OBSERVE_ONLY` regime monitor for long-horizon tasks."""

    INERTIA_BY_REGIME = {
        "ESTABLE": 12,
        "MODERADO": 5,
        "INESTABLE": 0,
    }

    def __init__(self, window: int = 12) -> None:
        self.term_u: float = 1.0
        self.observable: float = 1.0
        self.divergence: float = 0.0
        self.regime: str = "ESTABLE"
        self.previous_regime: str = "ESTABLE"
        self.inertia_cycles: int = 0
        self.transition_count: int = 0
        self._window = window
        self._tool_outcomes: deque[bool] = deque(maxlen=window)
        self._latencies: deque[float] = deque(maxlen=window)
        self._refutations: int = 0
        self._total_checks: int = 0

    def record_step(
        self,
        *,
        ok: bool,
        latency_sec: float,
        verification_refuted: bool = False,
        verification_ran: bool = False,
    ) -> dict[str, Any]:
        """Update pure data-driven health signals and return regime snapshot."""
        self._tool_outcomes.append(ok)
        self._latencies.append(max(1e-6, latency_sec))
        if verification_ran:
            self._total_checks += 1
            if verification_refuted:
                self._refutations += 1

        baseline = (
            statistics.median(self._latencies) if len(self._latencies) >= 2 else latency_sec
        )
        baseline = baseline if baseline > 0 else 1.0
        self.term_u = _clamp(math.exp(-abs(latency_sec - baseline) / baseline))

        if self.term_u >= 0.95:
            mem_regime = "ESTABLE"
        elif self.term_u >= 0.70:
            mem_regime = "MODERADO"
        else:
            mem_regime = "INESTABLE"

        self.divergence = abs(self.term_u - self.observable)
        if self.divergence > 0.25:
            self.observable = self.term_u
            self.inertia_cycles = 0
            mem_regime = "INESTABLE"
        else:
            alpha = 0.25 if mem_regime == "ESTABLE" else 0.5
            self.observable = (1.0 - alpha) * self.observable + alpha * self.term_u
            self.inertia_cycles = self.INERTIA_BY_REGIME.get(mem_regime, 0)

        n = len(self._tool_outcomes)
        failures = self._tool_outcomes.count(False)
        conflict = failures / n if n else 0.0
        if self._total_checks > 0:
            conflict = max(conflict, self._refutations / self._total_checks)
        sufficiency = (n - failures) / n if n else 1.0
        noise = 0.0
        if len(self._latencies) >= 3 and baseline > 0:
            noise = _clamp(statistics.pstdev(self._latencies) / baseline)

        if conflict > 0.65:
            classified = "CONFLICTO"
        elif sufficiency < 0.40 and n >= 4:
            classified = "INSUFICIENTE"
        elif noise > 0.30 and n >= 4:
            classified = "RUIDOSO"
        elif self.term_u < 0.75:
            classified = "MODERADO"
        else:
            classified = "ESTABLE"

        if classified != self.regime:
            self.previous_regime = self.regime
            self.regime = classified
            self.transition_count += 1

        return {
            "governance": {"enabled": False, "veto": False, "decision": "OBSERVE_ONLY"},
            "regime": self.regime,
            "term_u": round(self.term_u, 4),
            "observable": round(self.observable, 4),
            "conflict": round(conflict, 4),
            "sufficiency": round(sufficiency, 4),
            "noise": round(noise, 4),
            "transitions": self.transition_count,
        }


# ------------------------------------------------------------------------------
# Resource Homeostasis Monitor (adapted from hbag-spmm SOLARTEngine, Apache-2.0)
# ------------------------------------------------------------------------------


def _read_int_file(path: Path) -> int | None:
    try:
        raw = path.read_text(encoding="ascii").strip()
        if raw.lower() == "max":
            return None
        val = int(raw)
        return val if val >= 0 else None
    except (OSError, ValueError):
        return None


def _cgroup_dirs(controller: str) -> list[Path]:
    """Walk cgroup v1/v2 process hierarchy (adapted from PREDATOR/hardware.py)."""
    roots: list[Path] = []
    try:
        for line in Path("/proc/self/cgroup").read_text(encoding="ascii").splitlines():
            parts = line.split(":", 2)
            if len(parts) != 3:
                continue
            controllers, rel = parts[1], parts[2].lstrip("/")
            if not controllers or controller in controllers.split(","):
                mount = Path("/sys/fs/cgroup")
                roots.append(mount / rel)
    except OSError:
        pass
    roots.append(Path("/sys/fs/cgroup"))
    seen: set[Path] = set()
    ordered: list[Path] = []
    for root in roots:
        for d in (root, *root.parents):
            if d in seen or not str(d).startswith("/sys/fs/cgroup"):
                continue
            seen.add(d)
            ordered.append(d)
    return ordered


def available_memory_bytes() -> int | None:
    """Estimate RAM available to the container respecting cgroup limits and /proc/meminfo."""
    candidates: list[int] = []
    for d in _cgroup_dirs("memory"):
        for lim_name, cur_name in (
            ("memory.max", "memory.current"),
            ("memory.limit_in_bytes", "memory.usage_in_bytes"),
        ):
            lim = _read_int_file(d / lim_name)
            cur = _read_int_file(d / cur_name)
            if lim is not None and 0 < lim < (1 << 60) and cur is not None:
                rem = lim - cur
                if rem > 0:
                    candidates.append(rem)
    try:
        for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
            if line.startswith("MemAvailable:"):
                candidates.append(int(line.split()[1]) * 1024)
                break
    except (OSError, ValueError, IndexError):
        pass
    return min(candidates) if candidates else None


def effective_cpu_count() -> float | None:
    """Estimate CPUs available respecting cgroup quota and CPU affinity."""
    limits: list[float] = []
    for d in _cgroup_dirs("cpu"):
        try:
            quota_s, period_s = (d / "cpu.max").read_text(encoding="ascii").split()[:2]
            if quota_s != "max":
                q = int(quota_s) / int(period_s)
                if q > 0:
                    limits.append(q)
        except (OSError, ValueError, IndexError, ZeroDivisionError):
            pass
    try:
        aff = os.sched_getaffinity(0)
        if aff:
            limits.append(float(len(aff)))
    except (AttributeError, OSError):
        pass
    if not limits:
        c = os.cpu_count()
        return float(c) if c else None
    return min(limits)


def get_container_resource_profile() -> dict[str, Any]:
    """Return portable cgroup/procfs resource profile for the PLE Debian container."""
    avail = available_memory_bytes()
    cpus = effective_cpu_count()
    return {
        "available_memory_mb": round(avail / (1024 * 1024), 1) if avail is not None else None,
        "effective_cpus": round(cpus, 2) if cpus is not None else None,
        "recommended_max_message_bytes": (
            min(33_554_432, max(1_048_576, avail // 32)) if avail is not None else 33_554_432
        ),
    }


def read_container_memory_mb() -> dict[str, float]:
    """Return compact memory metrics for homeostasis monitoring."""
    avail = available_memory_bytes()
    info: dict[str, float] = {}
    if avail is not None:
        info["available_mb"] = round(avail / (1024 * 1024), 1)
    for d in _cgroup_dirs("memory"):
        lim = _read_int_file(d / "memory.max")
        cur = _read_int_file(d / "memory.current")
        if lim is not None and 0 < lim < (1 << 60) and cur is not None:
            info["cgroup_limit_mb"] = round(lim / (1024 * 1024), 1)
            info["cgroup_current_mb"] = round(cur / (1024 * 1024), 1)
            break
    return info


class ResourceHomeostasisMonitor:
    """Tracks execution latency homeostasis (`TERM_U`, `CV`) and RAM pressure."""

    def __init__(self, window: int = 16, v_xi: float = 14.9) -> None:
        self._latencies: deque[float] = deque(maxlen=window)
        self._v_xi = v_xi
        self._lock = threading.Lock()
        self.last_term_u: float = 1.0
        self.last_cv: float = 0.0
        self.last_mode: str = "balanced"

    def update(self, task_wall_sec: float) -> dict[str, Any]:
        with self._lock:
            self._latencies.append(max(0.01, task_wall_sec))
            xs = list(self._latencies)
            mean_x = statistics.mean(xs)
            var_x = statistics.pvariance(xs) if len(xs) > 1 else 0.0
            diffs = [abs(xs[i] - xs[i - 1]) for i in range(1, len(xs))]
            mean_diff = statistics.mean(diffs) if diffs else 0.0
            max_abs = max(abs(x) for x in xs)

            c_coh = 1.0 / (1.0 + var_x / max(1.0, mean_x * mean_x))
            b_bal = math.exp(-abs(mean_x - statistics.median(xs)) / max(1.0, mean_x))
            g_grad = 1.0 / (1.0 + mean_diff / max(1.0, mean_x))
            a_azar = math.exp(-abs(max_abs - self._v_xi) / self._v_xi)

            term_u = 0.60 * c_coh + 0.30 * b_bal + 0.05 * g_grad + 0.05 * a_azar
            cv = (math.sqrt(var_x) / mean_x) if mean_x > 0 else 0.0

            mem = read_container_memory_mb()
            mem_pressure = False
            if "cgroup_current_mb" in mem and "cgroup_limit_mb" in mem and mem["cgroup_limit_mb"] > 0:
                mem_pressure = (mem["cgroup_current_mb"] / mem["cgroup_limit_mb"]) > 0.85

            if mem_pressure or term_u < 0.50:
                mode = "conservative"
            elif cv >= 1.0:
                mode = "balanced"
            elif term_u >= 0.75:
                mode = "guided"
            else:
                mode = "dynamic"

            self.last_term_u = round(term_u, 4)
            self.last_cv = round(cv, 4)
            self.last_mode = mode
            return {
                "term_u": self.last_term_u,
                "cv": self.last_cv,
                "homeostasis_ok": term_u >= 0.50 and not mem_pressure,
                "pacing_mode": mode,
                "memory": mem,
            }


# ------------------------------------------------------------------------------
# Per-Task Telemetry Tracker & Summary
# ------------------------------------------------------------------------------


@dataclass(slots=True)
class TaskTelemetrySummary:
    """Final metrics snapshot for a single PLE task execution."""

    run_id: str
    task_id: str
    ablation_tag: str
    model_api: str
    status: str  # "completed" | "failed" | "timeout"
    verification_status: str  # "verified" | "refuted" | "inconclusive"
    started_at_utc: str
    finished_at_utc: str
    wall_time_sec: float
    llm_latency_sec: float = 0.0
    tool_latency_sec: float = 0.0
    verification_latency_sec: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    iterations: int = 0
    tool_calls_total: int = 0
    tool_calls_by_name: dict[str, int] = field(default_factory=dict)
    verification_attempts: int = 0
    repair_rounds: int = 0
    deliverables_verified: int = 0
    deliverables_refuted: int = 0
    deliverables_inconclusive: int = 0
    observer_regime: str = "ESTABLE"
    observer_transitions: int = 0
    error_category: str | None = None
    error_message: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TaskTelemetryTracker:
    """Thread-safe / async-friendly per-task metrics collector."""

    def __init__(
        self,
        *,
        run_id: str,
        task_id: str,
        ablation_tag: str,
        model_api: str,
        artifacts_dir: Path,
        cost_per_1m_input_usd: float = 0.0,
        cost_per_1m_output_usd: float = 0.0,
        enabled: bool = True,
        save_event_stream: bool = True,
        save_per_task_summary: bool = True,
    ) -> None:
        self.run_id = run_id
        self.task_id = task_id
        self.ablation_tag = ablation_tag
        self.model_api = model_api
        self.artifacts_dir = artifacts_dir
        self.cost_per_1m_input_usd = max(0.0, cost_per_1m_input_usd)
        self.cost_per_1m_output_usd = max(0.0, cost_per_1m_output_usd)
        self.enabled = enabled
        self.save_event_stream = save_event_stream
        self.save_per_task_summary = save_per_task_summary

        self._started_monotonic = time.monotonic()
        self._started_at_utc = utc_now_iso()
        self._lock = threading.Lock()

        self.llm_latency_sec = 0.0
        self.tool_latency_sec = 0.0
        self.verification_latency_sec = 0.0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.iterations = 0
        self.tool_calls_total = 0
        self.tool_calls_by_name: dict[str, int] = {}
        self.verification_attempts = 0
        self.repair_rounds = 0
        self.observer = ObservabilityMembrane()

        if self.enabled:
            self.artifacts_dir.mkdir(parents=True, exist_ok=True)
            (self.artifacts_dir / self.run_id).mkdir(parents=True, exist_ok=True)

    @property
    def elapsed_sec(self) -> float:
        return time.monotonic() - self._started_monotonic

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def estimated_cost_usd(self) -> float:
        in_cost = (self.prompt_tokens / 1_000_000.0) * self.cost_per_1m_input_usd
        out_cost = (self.completion_tokens / 1_000_000.0) * self.cost_per_1m_output_usd
        return round(in_cost + out_cost, 6)

    def record_event(self, stage: str, payload: dict[str, Any] | None = None) -> None:
        if not self.enabled or not self.save_event_stream:
            return
        record = {
            "ts_utc": utc_now_iso(),
            "elapsed_sec": round(self.elapsed_sec, 4),
            "run_id": self.run_id,
            "task_id": self.task_id,
            "ablation_tag": self.ablation_tag,
            "model_api": self.model_api,
            "stage": stage,
            "payload": payload or {},
        }
        event_path = self.artifacts_dir / f"{self.run_id}.events.jsonl"
        line = json.dumps(record, ensure_ascii=False, default=str) + "\n"
        with self._lock:
            with event_path.open("a", encoding="utf-8") as fh:
                fh.write(line)

    def record_llm_call(
        self,
        *,
        latency_sec: float,
        prompt_tokens: int,
        completion_tokens: int,
        iteration: int,
    ) -> None:
        self.llm_latency_sec += max(0.0, latency_sec)
        self.prompt_tokens += max(0, prompt_tokens)
        self.completion_tokens += max(0, completion_tokens)
        self.record_event(
            "llm_call",
            {
                "iteration": iteration,
                "latency_sec": round(latency_sec, 4),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "cumulative_tokens": self.total_tokens,
                "estimated_cost_usd": self.estimated_cost_usd,
            },
        )

    def record_tool_call(
        self,
        *,
        tool_name: str,
        latency_sec: float,
        success: bool,
        error: str | None = None,
    ) -> dict[str, Any]:
        self.tool_latency_sec += max(0.0, latency_sec)
        self.tool_calls_total += 1
        self.tool_calls_by_name[tool_name] = self.tool_calls_by_name.get(tool_name, 0) + 1
        obs = self.observer.record_step(ok=success, latency_sec=latency_sec)
        self.record_event(
            "tool_call",
            {
                "tool_name": tool_name,
                "latency_sec": round(latency_sec, 4),
                "success": success,
                "error": error,
                "observer": obs,
            },
        )
        return obs

    def record_verification(
        self,
        *,
        latency_sec: float,
        overall_status: str,
        counts: dict[str, int],
        repair_round: int = 0,
    ) -> dict[str, Any]:
        self.verification_latency_sec += max(0.0, latency_sec)
        self.verification_attempts += 1
        if repair_round > self.repair_rounds:
            self.repair_rounds = repair_round
        refuted = overall_status == "refuted"
        obs = self.observer.record_step(
            ok=not refuted,
            latency_sec=latency_sec,
            verification_refuted=refuted,
            verification_ran=True,
        )
        self.record_event(
            "verification",
            {
                "latency_sec": round(latency_sec, 4),
                "overall_status": overall_status,
                "counts": counts,
                "repair_round": repair_round,
                "observer": obs,
            },
        )
        return obs

    def finalize(
        self,
        *,
        status: str,
        verification_status: str,
        counts: dict[str, int] | None = None,
        error_category: str | None = None,
        error_message: str | None = None,
    ) -> TaskTelemetrySummary:
        counts = counts or {}
        summary = TaskTelemetrySummary(
            run_id=self.run_id,
            task_id=self.task_id,
            ablation_tag=self.ablation_tag,
            model_api=self.model_api,
            status=status,
            verification_status=verification_status,
            started_at_utc=self._started_at_utc,
            finished_at_utc=utc_now_iso(),
            wall_time_sec=round(self.elapsed_sec, 4),
            llm_latency_sec=round(self.llm_latency_sec, 4),
            tool_latency_sec=round(self.tool_latency_sec, 4),
            verification_latency_sec=round(self.verification_latency_sec, 4),
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            total_tokens=self.total_tokens,
            estimated_cost_usd=self.estimated_cost_usd,
            iterations=self.iterations,
            tool_calls_total=self.tool_calls_total,
            tool_calls_by_name=dict(self.tool_calls_by_name),
            verification_attempts=self.verification_attempts,
            repair_rounds=self.repair_rounds,
            deliverables_verified=counts.get("verified", 0),
            deliverables_refuted=counts.get("refuted", 0),
            deliverables_inconclusive=counts.get("inconclusive", 0),
            observer_regime=self.observer.regime,
            observer_transitions=self.observer.transition_count,
            error_category=error_category,
            error_message=error_message,
        )

        if self.enabled:
            self.record_event("task_finalized", summary.to_dict())
            summary_jsonl = self.artifacts_dir / f"{self.run_id}.summaries.jsonl"
            with self._lock:
                with summary_jsonl.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(summary.to_dict(), ensure_ascii=False) + "\n")

            if self.save_per_task_summary:
                safe_task = "".join(
                    ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in self.task_id
                )
                task_path = self.artifacts_dir / self.run_id / f"{safe_task}.summary.json"
                tmp_path = task_path.with_suffix(".tmp")
                tmp_path.write_text(
                    json.dumps(summary.to_dict(), indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                os.replace(tmp_path, task_path)

        return summary


# ------------------------------------------------------------------------------
# Ablation Aggregation & Causal Attribution (adapted from Google-Q-cvcc causal.py)
# ------------------------------------------------------------------------------


def classify_ablation_causal_role(
    effect_of_feature: float,
    effect_of_confounder: float,
    threshold: float = 0.05,
) -> str:
    """Distinguish direct score drivers from proxy indicators in ablation runs."""
    cand = abs(effect_of_feature) >= threshold
    lat = abs(effect_of_confounder) >= threshold
    if cand and not lat:
        return "direct_causal_driver"
    if not cand and lat:
        return "indicator_only"
    if cand and lat:
        return "mixed_driver_and_confounder"
    return "undetermined_at_threshold"


def select_minimum_action(
    options: list[dict[str, Any]],
    target_gain: float,
) -> dict[str, Any] | None:
    """Select the lowest-cost harness ablation reaching `target_gain` score delta."""
    feasible = [o for o in options if float(o.get("gain", 0.0)) >= target_gain]
    if not feasible:
        return None
    return min(feasible, key=lambda o: (float(o.get("cost_usd", 0.0)), -float(o.get("gain", 0.0))))


def summarize_ablation_run(summaries_jsonl_path: Path) -> dict[str, Any]:
    """Aggregate a `.summaries.jsonl` file into metrics for writeup plots/tables."""
    if not summaries_jsonl_path.exists():
        raise FileNotFoundError(f"Telemetry file not found: {summaries_jsonl_path}")

    rows: list[dict[str, Any]] = []
    for raw_line in summaries_jsonl_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line:
            rows.append(json.loads(line))

    if not rows:
        return {"count": 0, "tasks": []}

    count = len(rows)
    completed = sum(1 for r in rows if r.get("status") == "completed")
    verified = sum(1 for r in rows if r.get("verification_status") == "verified")
    refuted = sum(1 for r in rows if r.get("verification_status") == "refuted")
    inconclusive = sum(1 for r in rows if r.get("verification_status") == "inconclusive")

    total_cost = sum(float(r.get("estimated_cost_usd", 0.0)) for r in rows)
    total_tokens = sum(int(r.get("total_tokens", 0)) for r in rows)
    total_wall = sum(float(r.get("wall_time_sec", 0.0)) for r in rows)

    error_breakdown: dict[str, int] = {}
    regime_breakdown: dict[str, int] = {}
    for r in rows:
        if cat := r.get("error_category"):
            error_breakdown[cat] = error_breakdown.get(cat, 0) + 1
        reg = str(r.get("observer_regime") or "ESTABLE")
        regime_breakdown[reg] = regime_breakdown.get(reg, 0) + 1

    return {
        "run_id": rows[0].get("run_id"),
        "ablation_tag": rows[0].get("ablation_tag"),
        "model_api": rows[0].get("model_api"),
        "task_count": count,
        "completed_count": completed,
        "completion_rate": round(completed / count, 4),
        "verified_count": verified,
        "refuted_count": refuted,
        "inconclusive_count": inconclusive,
        "total_cost_usd": round(total_cost, 6),
        "mean_cost_usd": round(total_cost / count, 6),
        "total_tokens": total_tokens,
        "mean_tokens": round(total_tokens / count, 2),
        "mean_wall_time_sec": round(total_wall / count, 2),
        "error_breakdown": error_breakdown,
        "observer_regime_breakdown": regime_breakdown,
    }
