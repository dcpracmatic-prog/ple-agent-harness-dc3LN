"""Deterministic verification, tri-valued evidence gate, exact rational
interval arithmetic, and exhaustive finite-domain checks for PLE tasks.

Clean-room MIT implementation written for the PLE Agent Harness, synthesizing
verification design patterns from the author's repositories (`dcpracmatic-prog`):
- Exact rational interval arithmetic (`ExactInterval`) over `fractions.Fraction`.
- Exhaustive finite-domain condition checks (`exhaustive_property_check`),
  polynomial identity verification, and SHA-256 / optional HMAC-SHA256
  certificates with explicit `unrun_obligations`.
- Tri-valued `EvidenceGate` & `EvidenceOrigin` binding so unattested agent
  claims cannot pass verification.
- Conservative outward `math.nextafter` float projection bounds.
"""

from __future__ import annotations

import ast
import csv
import hashlib
import hmac
import json
import math
import os
import re
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from enum import Enum
from fractions import Fraction
from itertools import product
from math import isqrt
from pathlib import Path
from typing import Any, Callable, Iterable

import yaml


class VerificationStatus(str, Enum):
    """Tri-valued outcome for deterministic evidence gating."""

    VERIFIED = "verified"
    REFUTED = "refuted"
    INCONCLUSIVE = "inconclusive"


class EvidenceOrigin(str, Enum):
    """Origin of an evidence record (adapted from Nexus validation/types)."""

    DETERMINISTIC_RUNNER = "deterministic_runner"
    SUBPROCESS_VERIFIER = "subprocess_verifier"
    AGENT_CLAIMED = "agent_claimed"


@dataclass(slots=True)
class EvidenceRecord:
    """Immutable audit record produced by a deterministic check."""

    check_id: str
    category: str
    status: VerificationStatus
    target: str
    summary: str
    origin: EvidenceOrigin = EvidenceOrigin.DETERMINISTIC_RUNNER
    sha256: str | None = None
    byte_size: int | None = None
    exit_code: int | None = None
    metric_value: float | str | None = None
    counterexample: dict[str, Any] | None = None
    details: dict[str, Any] = field(default_factory=dict)
    timestamp_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["status"] = self.status.value
        data["origin"] = self.origin.value
        return data


@dataclass(slots=True)
class VerificationReport:
    """Aggregated tri-valued verification report gated by explicit evidence."""

    overall_status: VerificationStatus
    evidence: list[EvidenceRecord]
    counts: dict[str, int]
    gate_reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "overall_status": self.overall_status.value,
            "counts": self.counts,
            "gate_reason": self.gate_reason,
            "evidence": [rec.to_dict() for rec in self.evidence],
        }


class EvidenceGate:
    """Enforces that `verified` requires trusted execution evidence and zero refutations."""

    @staticmethod
    def evaluate(
        records: list[EvidenceRecord],
        *,
        require_evidence_gate: bool = True,
    ) -> VerificationReport:
        counts = {
            VerificationStatus.VERIFIED.value: 0,
            VerificationStatus.REFUTED.value: 0,
            VerificationStatus.INCONCLUSIVE.value: 0,
        }
        trusted_verified = 0
        untrusted_claims = 0

        for rec in records:
            counts[rec.status.value] += 1
            if rec.status == VerificationStatus.VERIFIED:
                if rec.origin == EvidenceOrigin.AGENT_CLAIMED:
                    untrusted_claims += 1
                else:
                    trusted_verified += 1

        if not records:
            status = (
                VerificationStatus.INCONCLUSIVE
                if require_evidence_gate
                else VerificationStatus.VERIFIED
            )
            reason = (
                "No deterministic verification checks were executed; cannot mark verified."
                if require_evidence_gate
                else "Evidence gate disabled (ablation mode)."
            )
            return VerificationReport(
                overall_status=status,
                evidence=records,
                counts=counts,
                gate_reason=reason,
            )

        if counts[VerificationStatus.REFUTED.value] > 0:
            return VerificationReport(
                overall_status=VerificationStatus.REFUTED,
                evidence=records,
                counts=counts,
                gate_reason=(
                    f"{counts[VerificationStatus.REFUTED.value]} check(s) failed deterministic "
                    "verification."
                ),
            )

        if require_evidence_gate and untrusted_claims > 0:
            return VerificationReport(
                overall_status=VerificationStatus.INCONCLUSIVE,
                evidence=records,
                counts=counts,
                gate_reason=(
                    f"{untrusted_claims} record(s) were agent-claimed without runner attestation."
                ),
            )

        if require_evidence_gate and counts[VerificationStatus.INCONCLUSIVE.value] > 0:
            return VerificationReport(
                overall_status=VerificationStatus.INCONCLUSIVE,
                evidence=records,
                counts=counts,
                gate_reason=(
                    f"{counts[VerificationStatus.INCONCLUSIVE.value]} check(s) remained "
                    "inconclusive under the evidence gate."
                ),
            )

        if trusted_verified == 0:
            return VerificationReport(
                overall_status=VerificationStatus.INCONCLUSIVE,
                evidence=records,
                counts=counts,
                gate_reason="Zero trusted verification evidence records produced.",
            )

        return VerificationReport(
            overall_status=VerificationStatus.VERIFIED,
            evidence=records,
            counts=counts,
            gate_reason=(
                f"All {trusted_verified} trusted check(s) passed with captured execution evidence."
            ),
        )


# ------------------------------------------------------------------------------
# Exact Rational & Interval Arithmetic (RR-PF + cande conservative bounds)
# ------------------------------------------------------------------------------


def _as_fraction(value: int | float | str | Decimal | Fraction) -> Fraction:
    if isinstance(value, Fraction):
        return value
    if isinstance(value, bool):
        raise ValueError("Boolean is not a valid numeric value for ExactInterval.")
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"Non-finite float not allowed: {value}")
    return Fraction(str(value))


def _is_square(n: int) -> int | None:
    if n < 0:
        return None
    r = isqrt(n)
    return r if r * r == n else None


def conservative_float_bounds(lo: Fraction, hi: Fraction) -> tuple[float, float]:
    """Convert exact Fractions to outward-rounded IEEE-754 floats (from cande/bounds.py)."""
    lo_f = float(lo)
    hi_f = float(hi)
    if math.isfinite(lo_f) and Fraction.from_float(lo_f) > lo:
        lo_f = math.nextafter(lo_f, -math.inf)
    if math.isfinite(hi_f) and Fraction.from_float(hi_f) < hi:
        hi_f = math.nextafter(hi_f, math.inf)
    return lo_f, hi_f


class ExactInterval:
    """Exact rational number or certified rational enclosure [lo, hi] over `Fraction`."""

    __slots__ = ("_lo", "_hi")

    def __init__(self, value: Any, err: Any = 0) -> None:
        if isinstance(value, ExactInterval):
            radius = _as_fraction(err)
            if radius < 0:
                raise ValueError("Error radius must be non-negative.")
            self._lo = value._lo - radius
            self._hi = value._hi + radius
            return
        center = _as_fraction(value)
        radius = _as_fraction(err)
        if radius < 0:
            raise ValueError("Error radius must be non-negative.")
        self._lo = center - radius
        self._hi = center + radius

    @classmethod
    def from_float(cls, x: float) -> ExactInterval:
        if not math.isfinite(x):
            raise ValueError(f"Non-finite float: {x}")
        obj = object.__new__(cls)
        f = Fraction(x)
        obj._lo = f
        obj._hi = f
        return obj

    @classmethod
    def _from_bounds(cls, lo: Fraction, hi: Fraction) -> ExactInterval:
        if lo > hi:
            raise ValueError(f"Invalid interval bounds: [{lo}, {hi}]")
        obj = object.__new__(cls)
        obj._lo = lo
        obj._hi = hi
        return obj

    @classmethod
    def parse(cls, text: str) -> ExactInterval:
        t = str(text).strip()
        if "/" in t:
            return cls(Fraction(t))
        if "(" in t and ")" in t:
            t = t.replace("(", "[").replace(")", "]")
        match = re.fullmatch(r"([+-]?)(\d*)(?:\.(\d*))?(?:\[(\d+)\])?", t)
        if not match:
            raise ValueError(f"Invalid rational literal: {text!r}")
        sign_text, whole, finite, repeat = match.groups()
        if whole == "" and finite == "" and repeat is None:
            raise ValueError(f"Invalid rational literal: {text!r}")
        sign = -1 if sign_text == "-" else 1
        whole = whole or "0"
        finite = finite or ""
        if repeat is None:
            digits = whole + finite
            return cls(sign * Fraction(int(digits), 10 ** len(finite)))
        if "." not in t:
            raise ValueError("Repeating digits must follow a decimal point.")
        prefix = int(whole + finite)
        full = int(whole + finite + repeat)
        denom = (10 ** len(finite)) * (10 ** len(repeat) - 1)
        return cls(sign * Fraction(full - prefix, denom))

    @property
    def lo(self) -> Fraction:
        return self._lo

    @property
    def hi(self) -> Fraction:
        return self._hi

    @property
    def exact(self) -> Fraction | None:
        return self._lo if self._lo == self._hi else None

    @property
    def center(self) -> Fraction:
        return (self._lo + self._hi) / 2

    @property
    def radius(self) -> Fraction:
        return (self._hi - self._lo) / 2

    @property
    def width(self) -> Fraction:
        return self._hi - self._lo

    def bounds(self) -> tuple[Fraction, Fraction]:
        return self._lo, self._hi

    def contains(self, value: Any) -> bool:
        if isinstance(value, ExactInterval):
            return self._lo <= value._lo and value._hi <= self._hi
        return self._lo <= _as_fraction(value) <= self._hi

    def overlaps(self, other: ExactInterval) -> bool:
        return self._lo <= other._hi and other._lo <= self._hi

    def __abs__(self) -> ExactInterval:
        if self._lo >= 0:
            return self
        if self._hi <= 0:
            return -self
        return self._from_bounds(Fraction(0), max(-self._lo, self._hi))

    def __neg__(self) -> ExactInterval:
        return self._from_bounds(-self._hi, -self._lo)

    def __add__(self, other: Any) -> ExactInterval:
        o = other if isinstance(other, ExactInterval) else ExactInterval(other)
        return self._from_bounds(self._lo + o._lo, self._hi + o._hi)

    __radd__ = __add__

    def __sub__(self, other: Any) -> ExactInterval:
        o = other if isinstance(other, ExactInterval) else ExactInterval(other)
        return self + (-o)

    def __rsub__(self, other: Any) -> ExactInterval:
        return ExactInterval(other) - self

    def __mul__(self, other: Any) -> ExactInterval:
        o = other if isinstance(other, ExactInterval) else ExactInterval(other)
        products = (
            self._lo * o._lo,
            self._lo * o._hi,
            self._hi * o._lo,
            self._hi * o._hi,
        )
        return self._from_bounds(min(products), max(products))

    __rmul__ = __mul__

    def __truediv__(self, other: Any) -> ExactInterval:
        o = other if isinstance(other, ExactInterval) else ExactInterval(other)
        if o._lo <= 0 <= o._hi:
            raise ZeroDivisionError("Divisor interval contains zero.")
        reciprocals = (1 / o._lo, 1 / o._hi)
        recip = self._from_bounds(min(reciprocals), max(reciprocals))
        return self * recip

    def __rtruediv__(self, other: Any) -> ExactInterval:
        return ExactInterval(other) / self

    def __pow__(self, exponent: int) -> ExactInterval:
        if not isinstance(exponent, int) or isinstance(exponent, bool):
            raise TypeError("ExactInterval exponent must be an integer.")
        if exponent == 0:
            return ExactInterval(1)
        if exponent < 0:
            return ExactInterval(1) / (self ** (-exponent))
        if exponent % 2 == 1 or self._lo >= 0 or self._hi <= 0:
            vals = (self._lo**exponent, self._hi**exponent)
            return self._from_bounds(min(vals), max(vals))
        return self._from_bounds(
            Fraction(0), max(self._lo**exponent, self._hi**exponent)
        )

    @staticmethod
    def _sqrt_bounds(value: Fraction, digits: int) -> tuple[Fraction, Fraction]:
        if value < 0:
            raise ValueError("Square root of negative rational.")
        scale = 10**digits
        k = isqrt((value.numerator * scale * scale) // value.denominator)
        lower = Fraction(k, scale)
        if lower * lower == value:
            return lower, lower
        return lower, Fraction(k + 1, scale)

    def sqrt(self, digits: int = 30) -> ExactInterval:
        if digits < 0:
            raise ValueError("digits must be non-negative.")
        if self._lo < 0:
            raise ValueError("Interval includes negative values for sqrt.")
        if self.exact is not None:
            nr = _is_square(self.exact.numerator)
            dr = _is_square(self.exact.denominator)
            if nr is not None and dr is not None:
                return ExactInterval(Fraction(nr, dr))
        lo, _ = self._sqrt_bounds(self._lo, digits)
        _, hi = self._sqrt_bounds(self._hi, digits)
        return self._from_bounds(lo, hi)

    @staticmethod
    def _exp_bounds(value: Fraction, digits: int) -> tuple[Fraction, Fraction]:
        if value == 0:
            return Fraction(1), Fraction(1)
        if abs(value) > 1000:
            raise ValueError("exp: |x| > 1000 exceeds enclosure budget.")
        scale = 10**digits
        m = 0
        r = value
        while abs(r) > Fraction(1, 2):
            r /= 2
            m += 1
        ceil_q = -(-value.numerator // value.denominator)
        bound = Fraction(3) ** ceil_q if ceil_q > 0 else Fraction(1)
        eps0 = Fraction(1, 2 * scale * (4 ** (m + 1)) * bound)
        total = Fraction(1)
        term = Fraction(1)
        k = 0
        while 2 * abs(term * r / (k + 1)) > eps0:
            k += 1
            term = term * r / k
            total += term
        lo = max(Fraction(0), total - eps0)
        hi = total + eps0
        for _ in range(m):
            lo, hi = lo * lo, hi * hi
        return lo, hi

    def exp(self, digits: int = 30) -> ExactInterval:
        if digits < 0:
            raise ValueError("digits must be non-negative.")
        if abs(self._lo) > 1000 or abs(self._hi) > 1000:
            raise ValueError("exp: |x| > 1000 exceeds enclosure budget.")
        lo, _ = self._exp_bounds(self._lo, digits)
        _, hi = self._exp_bounds(self._hi, digits)
        return self._from_bounds(lo, hi)

    @staticmethod
    def _atanh_bounds(y: Fraction, eps: Fraction) -> tuple[Fraction, Fraction]:
        total = Fraction(0)
        term = y
        k = 0
        while 2 * abs(term) > eps / 2:
            total += term
            k += 1
            term = (y ** (2 * k + 1)) / (2 * k + 1)
        return total - eps / 2, total + eps / 2

    @staticmethod
    def _log_bounds(value: Fraction, digits: int) -> tuple[Fraction, Fraction]:
        if value == 1:
            return Fraction(0), Fraction(0)
        scale = 10**digits
        e = 0
        m = value
        while m >= 2:
            m /= 2
            e += 1
        while m < 1:
            m *= 2
            e -= 1
        eps_m = Fraction(1, 4 * scale)
        eps_log2 = Fraction(1, 4 * scale * (abs(e) + 1))
        y = (m - 1) / (m + 1)
        lo_a, hi_a = ExactInterval._atanh_bounds(y, eps_m / 2)
        lo_m, hi_m = 2 * lo_a, 2 * hi_a
        lo_2a, hi_2a = ExactInterval._atanh_bounds(Fraction(1, 3), eps_log2 / 2)
        lo_2, hi_2 = 2 * lo_2a, 2 * hi_2a
        if e >= 0:
            elo, ehi = e * lo_2, e * hi_2
        else:
            elo, ehi = e * hi_2, e * lo_2
        return lo_m + elo, hi_m + ehi

    def log(self, digits: int = 30) -> ExactInterval:
        if digits < 0:
            raise ValueError("digits must be non-negative.")
        if self._lo <= 0:
            raise ValueError("log requires strictly positive interval (lo > 0).")
        lo, _ = self._log_bounds(self._lo, digits)
        _, hi = self._log_bounds(self._hi, digits)
        return self._from_bounds(lo, hi)

    def to_dict(self) -> dict[str, Any]:
        lo_f, hi_f = conservative_float_bounds(self._lo, self._hi)
        return {
            "lo_fraction": str(self._lo),
            "hi_fraction": str(self._hi),
            "lo_float_conservative": lo_f,
            "hi_float_conservative": hi_f,
            "center_float": float(self.center),
            "radius_float": float(self.radius),
            "is_exact": self._lo == self._hi,
        }


def exact_sum(values: list[Any]) -> ExactInterval:
    """Exact rational sum with zero floating-point cancellation."""
    total = ExactInterval(0)
    for v in values:
        total = total + (v if isinstance(v, ExactInterval) else ExactInterval(v))
    return total


def evaluate_exact_interval_expr(
    expr: str,
    variables: dict[str, Any] | None = None,
    *,
    digits: int = 30,
) -> ExactInterval:
    """Safely evaluate an engineering math expression using certified ExactIntervals."""
    env: dict[str, ExactInterval] = {}
    for k, v in (variables or {}).items():
        if isinstance(v, ExactInterval):
            env[k] = v
        elif isinstance(v, dict):
            env[k] = ExactInterval(v["value"], v.get("err", 0))
        else:
            env[k] = ExactInterval(v)

    tree = ast.parse(expr.strip().replace("^", "**"), mode="eval")

    def _eval(node: ast.AST) -> ExactInterval:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return ExactInterval(node.value)
        if isinstance(node, ast.Name):
            if node.id not in env:
                raise ValueError(f"Unknown variable in exact interval expression: {node.id}")
            return env[node.id]
        if isinstance(node, ast.UnaryOp):
            val = _eval(node.operand)
            if isinstance(node.op, ast.USub):
                return -val
            if isinstance(node.op, ast.UAdd):
                return val
            raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
        if isinstance(node, ast.BinOp):
            left = _eval(node.left)
            if isinstance(node.op, ast.Pow):
                if isinstance(node.right, ast.Constant) and isinstance(node.right.value, int):
                    return left ** node.right.value
                if (
                    isinstance(node.right, ast.UnaryOp)
                    and isinstance(node.right.op, ast.USub)
                    and isinstance(node.right.operand, ast.Constant)
                    and isinstance(node.right.operand.value, int)
                ):
                    return left ** (-node.right.operand.value)
                raise ValueError("ExactInterval power exponent must be an integer constant.")
            right = _eval(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
            raise ValueError(f"Unsupported binary operator: {type(node.op).__name__}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = node.func.id
            args = [_eval(a) for a in node.args]
            if fn == "sqrt" and len(args) == 1:
                return args[0].sqrt(digits=digits)
            if fn == "exp" and len(args) == 1:
                return args[0].exp(digits=digits)
            if fn == "log" and len(args) == 1:
                return args[0].log(digits=digits)
            if fn == "abs" and len(args) == 1:
                return abs(args[0])
            if fn == "interval" and len(args) == 2:
                return ExactInterval(args[0], args[1].hi)
            raise ValueError(f"Unsupported function call: {fn}")
        raise ValueError(f"Unsupported expression node: {ast.dump(node)}")

    return _eval(tree)


def verify_interval_containment(
    *,
    check_id: str,
    target: str,
    expr: str,
    variables: dict[str, Any] | None = None,
    claimed_value: float | str | None = None,
    allowed_interval: tuple[Any, Any] | None = None,
    digits: int = 30,
) -> EvidenceRecord:
    """Independently recompute an engineering quantity as a certified ExactInterval."""
    try:
        enclosure = evaluate_exact_interval_expr(expr, variables=variables, digits=digits)
    except Exception as exc:
        return EvidenceRecord(
            check_id=check_id,
            category="exact_interval_check",
            status=VerificationStatus.REFUTED,
            target=target,
            summary=f"Exact interval evaluation failed: {exc}",
        )

    if allowed_interval is not None:
        lo_a = _as_fraction(allowed_interval[0])
        hi_a = _as_fraction(allowed_interval[1])
        allowed = ExactInterval._from_bounds(lo_a, hi_a)
        if not allowed.contains(enclosure):
            return EvidenceRecord(
                check_id=check_id,
                category="exact_interval_check",
                status=VerificationStatus.REFUTED,
                target=target,
                summary=(
                    f"Certified enclosure [{float(enclosure.lo):.6g}, {float(enclosure.hi):.6g}] "
                    f"falls outside allowed bounds [{float(lo_a):.6g}, {float(hi_a):.6g}]."
                ),
                details=enclosure.to_dict(),
            )

    if claimed_value is not None:
        claimed_iv = ExactInterval(claimed_value)
        if not enclosure.overlaps(claimed_iv) and not enclosure.contains(claimed_iv):
            tol_iv = ExactInterval(enclosure.center, max(enclosure.radius, Fraction(1, 10**6)))
            if not tol_iv.contains(claimed_iv):
                return EvidenceRecord(
                    check_id=check_id,
                    category="exact_interval_check",
                    status=VerificationStatus.REFUTED,
                    target=target,
                    summary=(
                        f"Claimed value {claimed_value} contradicts certified interval "
                        f"[{float(enclosure.lo):.8g}, {float(enclosure.hi):.8g}]."
                    ),
                    details=enclosure.to_dict(),
                )

    return EvidenceRecord(
        check_id=check_id,
        category="exact_interval_check",
        status=VerificationStatus.VERIFIED,
        target=target,
        summary=(
            f"Exact interval verified: center={float(enclosure.center):.8g}, "
            f"radius={float(enclosure.radius):.3e}."
        ),
        metric_value=float(enclosure.center),
        details=enclosure.to_dict(),
    )


# ------------------------------------------------------------------------------
# Exhaustive Finite-Domain Property Sweeps (from verificacion_formal/fvcore)
# ------------------------------------------------------------------------------


def exhaustive_property_check(
    *,
    check_id: str,
    target: str,
    domains: dict[str, Iterable[Any]],
    predicate: Callable[..., bool],
    assume: Callable[..., bool] | None = None,
    max_cases: int = 250_000,
) -> EvidenceRecord:
    """Exhaustively test a finite engineering domain (no random sampling).

    Returns VERIFIED only if every valid tuple passes `predicate`; returns
    REFUTED with the exact failing `counterexample` on the first violation.
    """
    doms = {k: list(v) for k, v in domains.items()}
    if not doms:
        return EvidenceRecord(
            check_id=check_id,
            category="exhaustive_sweep",
            status=VerificationStatus.INCONCLUSIVE,
            target=target,
            summary="Empty parameter domain supplied for exhaustive sweep.",
        )

    size = 1
    for vals in doms.values():
        size *= len(vals)
    if size > max_cases:
        return EvidenceRecord(
            check_id=check_id,
            category="exhaustive_sweep",
            status=VerificationStatus.INCONCLUSIVE,
            target=target,
            summary=f"Domain size {size} exceeds max_cases={max_cases}; narrow bounds.",
        )

    keys = list(doms.keys())
    checked = 0
    for vals in product(*(doms[k] for k in keys)):
        kw = dict(zip(keys, vals, strict=True))
        if assume is not None and not assume(**kw):
            continue
        checked += 1
        try:
            ok = bool(predicate(**kw))
        except Exception as exc:
            kw["__exception__"] = f"{type(exc).__name__}: {exc}"
            return EvidenceRecord(
                check_id=check_id,
                category="exhaustive_sweep",
                status=VerificationStatus.REFUTED,
                target=target,
                summary=f"Property raised exception on case #{checked}: {kw['__exception__']}",
                counterexample=kw,
                metric_value=checked,
            )
        if not ok:
            return EvidenceRecord(
                check_id=check_id,
                category="exhaustive_sweep",
                status=VerificationStatus.REFUTED,
                target=target,
                summary=f"Property refuted on case #{checked}; counterexample captured.",
                counterexample=kw,
                metric_value=checked,
            )

    return EvidenceRecord(
        check_id=check_id,
        category="exhaustive_sweep",
        status=VerificationStatus.VERIFIED,
        target=target,
        summary=f"Exhaustively verified across all {checked} declared parameter combinations.",
        metric_value=checked,
    )


def verify_exhaustive_expression(
    *,
    check_id: str,
    target: str,
    domains: dict[str, list[Any]],
    condition_expr: str,
    max_cases: int = 100_000,
) -> EvidenceRecord:
    """Safely evaluate a boolean/comparison Python expression over a finite grid."""
    tree = ast.parse(condition_expr.strip(), mode="eval")
    allowed_funcs: dict[str, Any] = {
        "abs": abs,
        "min": min,
        "max": max,
        "sqrt": math.sqrt,
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "exp": math.exp,
        "log": math.log,
    }

    def _eval_node(node: ast.AST, env: dict[str, Any]) -> Any:
        if isinstance(node, ast.Expression):
            return _eval_node(node.body, env)
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            raise ValueError(f"Unknown symbol: {node.id}")
        if isinstance(node, ast.UnaryOp):
            v = _eval_node(node.operand, env)
            if isinstance(node.op, ast.USub):
                return -v
            if isinstance(node.op, ast.UAdd):
                return +v
            if isinstance(node.op, ast.Not):
                return not v
        if isinstance(node, ast.BinOp):
            l, r = _eval_node(node.left, env), _eval_node(node.right, env)
            if isinstance(node.op, ast.Add):
                return l + r
            if isinstance(node.op, ast.Sub):
                return l - r
            if isinstance(node.op, ast.Mult):
                return l * r
            if isinstance(node.op, ast.Div):
                return l / r
            if isinstance(node.op, ast.Pow):
                return l**r
            if isinstance(node.op, ast.Mod):
                return l % r
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                return all(_eval_node(v, env) for v in node.values)
            if isinstance(node.op, ast.Or):
                return any(_eval_node(v, env) for v in node.values)
        if isinstance(node, ast.Compare):
            left = _eval_node(node.left, env)
            for op, comp in zip(node.ops, node.comparators, strict=True):
                right = _eval_node(comp, env)
                ok = (
                    (isinstance(op, ast.Lt) and left < right)
                    or (isinstance(op, ast.LtE) and left <= right)
                    or (isinstance(op, ast.Gt) and left > right)
                    or (isinstance(op, ast.GtE) and left >= right)
                    or (isinstance(op, ast.Eq) and left == right)
                    or (isinstance(op, ast.NotEq) and left != right)
                )
                if not ok:
                    return False
                left = right
            return True
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = allowed_funcs.get(node.func.id)
            if fn is None:
                raise ValueError(f"Disallowed function in sweep: {node.func.id}")
            return fn(*[_eval_node(a, env) for a in node.args])
        raise ValueError(f"Unsupported AST construct in sweep: {ast.dump(node)}")

    return exhaustive_property_check(
        check_id=check_id,
        target=target,
        domains=domains,
        predicate=lambda **kw: bool(_eval_node(tree, kw)),
        max_cases=max_cases,
    )


def polynomial_identity_check(
    f: Callable[..., int],
    g: Callable[..., int],
    *,
    nvars: int,
    deg: int,
) -> bool:
    """Exact algebraic check over {0..deg}^nvars (from verificacion_formal/fvcore/intervals.py)."""
    return all(f(*pt) == g(*pt) for pt in product(range(deg + 1), repeat=nvars))


# ------------------------------------------------------------------------------
# Tamper-Evident Verification Certificate (from verificacion_formal/certificate.py)
# ------------------------------------------------------------------------------


def build_verification_certificate(
    *,
    run_id: str,
    task_id: str,
    report: VerificationReport,
    deliverable_paths: list[Path],
    unrun_obligations: list[str] | None = None,
    hmac_key: bytes | None = None,
) -> dict[str, Any]:
    """Build a self-contained certificate binding deliverables (SHA-256) to evidence."""
    artifacts: dict[str, dict[str, Any]] = {}
    for p in deliverable_paths:
        if p.exists() and p.is_file():
            artifacts[str(p)] = {"exists": True, "sha256": _sha256_file(p), "bytes": p.stat().st_size}
        else:
            artifacts[str(p)] = {"exists": False, "sha256": None, "bytes": 0}

    cert: dict[str, Any] = {
        "schema": "ple.certificate.v1",
        "run_id": run_id,
        "task_id": task_id,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "overall_status": report.overall_status.value,
        "gate_reason": report.gate_reason,
        "counts": report.counts,
        "artifacts": artifacts,
        "evidence": [r.to_dict() for r in report.evidence],
        "unrun_obligations": unrun_obligations or [],
        "scope_limits": [
            "Verification covers checked deterministic properties, file formats, units, and intervals only.",
            "External physical assumptions not encoded as checks remain outside the certificate scope.",
        ],
    }

    key = hmac_key
    if key is None and (env_secret := os.environ.get("PLE_CERT_HMAC_KEY", "").strip()):
        key = env_secret.encode("utf-8")
    if key:
        body = json.dumps(cert, sort_keys=True, ensure_ascii=False).encode("utf-8")
        cert["hmac_sha256"] = hmac.new(key, body, hashlib.sha256).hexdigest()

    return cert


# ------------------------------------------------------------------------------
# Deliverable, Format, Numeric, Dimensional, and Subprocess Verifiers
# ------------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_deliverable_file(
    path: Path,
    *,
    expected_format: str | None = None,
    min_bytes: int = 1,
) -> list[EvidenceRecord]:
    """Verify file existence, non-emptiness, SHA-256, and basic structural format."""
    records: list[EvidenceRecord] = []
    target_str = str(path)

    if not path.exists():
        records.append(
            EvidenceRecord(
                check_id=f"exists:{path.name}",
                category="deliverable_existence",
                status=VerificationStatus.REFUTED,
                target=target_str,
                summary=f"Required deliverable does not exist: {target_str}",
            )
        )
        return records

    if not path.is_file():
        records.append(
            EvidenceRecord(
                check_id=f"is_file:{path.name}",
                category="deliverable_existence",
                status=VerificationStatus.REFUTED,
                target=target_str,
                summary=f"Target path exists but is not a regular file: {target_str}",
            )
        )
        return records

    size = path.stat().st_size
    sha = _sha256_file(path)
    if size < min_bytes:
        records.append(
            EvidenceRecord(
                check_id=f"non_empty:{path.name}",
                category="deliverable_existence",
                status=VerificationStatus.REFUTED,
                target=target_str,
                summary=f"Deliverable is smaller than {min_bytes} bytes (actual={size}).",
                sha256=sha,
                byte_size=size,
            )
        )
        return records

    records.append(
        EvidenceRecord(
            check_id=f"exists:{path.name}",
            category="deliverable_existence",
            status=VerificationStatus.VERIFIED,
            target=target_str,
            summary=f"Deliverable exists ({size} bytes).",
            sha256=sha,
            byte_size=size,
        )
    )

    fmt = (expected_format or path.suffix.lstrip(".")).lower()
    if fmt:
        records.append(verify_file_format(path, fmt=fmt, sha256=sha, byte_size=size))

    return records


def verify_file_format(
    path: Path,
    *,
    fmt: str,
    sha256: str | None = None,
    byte_size: int | None = None,
) -> EvidenceRecord:
    """Deterministically validate file structure/syntax for common engineering formats."""
    target_str = str(path)
    sha = sha256 or _sha256_file(path)
    size = byte_size if byte_size is not None else path.stat().st_size
    fmt = fmt.lower().strip(".")

    try:
        if fmt == "json":
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                _check_finite_numbers(data)
            return EvidenceRecord(
                check_id=f"format_json:{path.name}",
                category="format_validation",
                status=VerificationStatus.VERIFIED,
                target=target_str,
                summary="Valid UTF-8 JSON with finite numeric values.",
                sha256=sha,
                byte_size=size,
            )

        if fmt in ("yaml", "yml"):
            yaml.safe_load(path.read_text(encoding="utf-8"))
            return EvidenceRecord(
                check_id=f"format_yaml:{path.name}",
                category="format_validation",
                status=VerificationStatus.VERIFIED,
                target=target_str,
                summary="Valid UTF-8 YAML.",
                sha256=sha,
                byte_size=size,
            )

        if fmt == "csv":
            with path.open("r", encoding="utf-8", newline="") as fh:
                reader = list(csv.reader(fh))
            if not reader:
                raise ValueError("CSV file contains zero rows.")
            return EvidenceRecord(
                check_id=f"format_csv:{path.name}",
                category="format_validation",
                status=VerificationStatus.VERIFIED,
                target=target_str,
                summary=f"Valid CSV with {len(reader)} row(s).",
                sha256=sha,
                byte_size=size,
                metric_value=len(reader),
            )

        if fmt == "py":
            ast.parse(path.read_text(encoding="utf-8"), filename=target_str)
            return EvidenceRecord(
                check_id=f"format_python:{path.name}",
                category="format_validation",
                status=VerificationStatus.VERIFIED,
                target=target_str,
                summary="Valid Python AST syntax.",
                sha256=sha,
                byte_size=size,
            )

        if fmt == "pdf":
            header = path.read_bytes()[:5]
            if header != b"%PDF-":
                raise ValueError(f"Invalid PDF header: {header!r}")
            return EvidenceRecord(
                check_id=f"format_pdf:{path.name}",
                category="format_validation",
                status=VerificationStatus.VERIFIED,
                target=target_str,
                summary="Valid PDF magic header (%PDF-).",
                sha256=sha,
                byte_size=size,
            )

        if fmt == "png":
            header = path.read_bytes()[:8]
            if header != b"\x89PNG\r\n\x1a\n":
                raise ValueError("Invalid PNG magic bytes.")
            return EvidenceRecord(
                check_id=f"format_png:{path.name}",
                category="format_validation",
                status=VerificationStatus.VERIFIED,
                target=target_str,
                summary="Valid PNG magic header.",
                sha256=sha,
                byte_size=size,
            )

        if fmt in ("step", "stp"):
            text_head = path.read_text(encoding="utf-8", errors="replace")[:512]
            if "ISO-10303-21;" not in text_head:
                raise ValueError("Missing ISO-10303-21 STEP header.")
            return EvidenceRecord(
                check_id=f"format_step:{path.name}",
                category="format_validation",
                status=VerificationStatus.VERIFIED,
                target=target_str,
                summary="Valid ISO-10303-21 STEP CAD header.",
                sha256=sha,
                byte_size=size,
            )

        if fmt in ("txt", "md", "rst", "log"):
            text = path.read_text(encoding="utf-8")
            if not text.strip():
                raise ValueError("Text deliverable contains only whitespace.")
            return EvidenceRecord(
                check_id=f"format_text:{path.name}",
                category="format_validation",
                status=VerificationStatus.VERIFIED,
                target=target_str,
                summary=f"Valid non-empty UTF-8 text ({len(text)} chars).",
                sha256=sha,
                byte_size=size,
            )

        return EvidenceRecord(
            check_id=f"format_generic:{path.name}",
            category="format_validation",
            status=VerificationStatus.INCONCLUSIVE,
            target=target_str,
            summary=f"No specialized structural parser registered for '.{fmt}'.",
            sha256=sha,
            byte_size=size,
        )

    except Exception as exc:
        return EvidenceRecord(
            check_id=f"format_{fmt}:{path.name}",
            category="format_validation",
            status=VerificationStatus.REFUTED,
            target=target_str,
            summary=f"Format validation failed for '.{fmt}': {exc}",
            sha256=sha,
            byte_size=size,
        )


def _check_finite_numbers(obj: Any, path: str = "$") -> None:
    if isinstance(obj, float) and not math.isfinite(obj):
        raise ValueError(f"Non-finite float at {path}: {obj}")
    if isinstance(obj, dict):
        for k, v in obj.items():
            _check_finite_numbers(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _check_finite_numbers(item, f"{path}[{idx}]")


def verify_numeric_tolerance(
    *,
    check_id: str,
    target: str,
    actual: float,
    expected: float | None = None,
    rel_tol: float = 1e-3,
    abs_tol: float = 1e-6,
    min_value: float | None = None,
    max_value: float | None = None,
) -> EvidenceRecord:
    """Validate finite value, optional bounds, and optional tolerance against reference."""
    if not math.isfinite(actual):
        return EvidenceRecord(
            check_id=check_id,
            category="numerical_check",
            status=VerificationStatus.REFUTED,
            target=target,
            summary=f"Non-finite numeric value: {actual}",
        )

    if min_value is not None and actual < min_value:
        return EvidenceRecord(
            check_id=check_id,
            category="numerical_check",
            status=VerificationStatus.REFUTED,
            target=target,
            summary=f"Value {actual} violates lower bound {min_value}.",
            metric_value=actual,
        )

    if max_value is not None and actual > max_value:
        return EvidenceRecord(
            check_id=check_id,
            category="numerical_check",
            status=VerificationStatus.REFUTED,
            target=target,
            summary=f"Value {actual} violates upper bound {max_value}.",
            metric_value=actual,
        )

    if expected is not None:
        if not math.isfinite(expected):
            return EvidenceRecord(
                check_id=check_id,
                category="numerical_check",
                status=VerificationStatus.INCONCLUSIVE,
                target=target,
                summary=f"Reference value is non-finite: {expected}",
            )
        if not math.isclose(actual, expected, rel_tol=rel_tol, abs_tol=abs_tol):
            return EvidenceRecord(
                check_id=check_id,
                category="numerical_check",
                status=VerificationStatus.REFUTED,
                target=target,
                summary=(
                    f"Tolerance mismatch: actual={actual}, expected={expected} "
                    f"(rel_tol={rel_tol}, abs_tol={abs_tol})."
                ),
                metric_value=actual,
            )

    return EvidenceRecord(
        check_id=check_id,
        category="numerical_check",
        status=VerificationStatus.VERIFIED,
        target=target,
        summary=f"Numeric check passed (value={actual}).",
        metric_value=actual,
    )


# Base SI dimension vector: (M, L, T, I, Theta, N, J)
_SI_UNIT_VECTORS: dict[str, tuple[int, int, int, int, int, int, int]] = {
    "1": (0, 0, 0, 0, 0, 0, 0),
    "dimensionless": (0, 0, 0, 0, 0, 0, 0),
    "kg": (1, 0, 0, 0, 0, 0, 0),
    "g": (1, 0, 0, 0, 0, 0, 0),
    "m": (0, 1, 0, 0, 0, 0, 0),
    "mm": (0, 1, 0, 0, 0, 0, 0),
    "cm": (0, 1, 0, 0, 0, 0, 0),
    "km": (0, 1, 0, 0, 0, 0, 0),
    "s": (0, 0, 1, 0, 0, 0, 0),
    "a": (0, 0, 0, 1, 0, 0, 0),
    "k": (0, 0, 0, 0, 1, 0, 0),
    "mol": (0, 0, 0, 0, 0, 1, 0),
    "cd": (0, 0, 0, 0, 0, 0, 1),
    "n": (1, 1, -2, 0, 0, 0, 0),
    "kn": (1, 1, -2, 0, 0, 0, 0),
    "pa": (1, -1, -2, 0, 0, 0, 0),
    "kpa": (1, -1, -2, 0, 0, 0, 0),
    "mpa": (1, -1, -2, 0, 0, 0, 0),
    "gpa": (1, -1, -2, 0, 0, 0, 0),
    "j": (1, 2, -2, 0, 0, 0, 0),
    "kj": (1, 2, -2, 0, 0, 0, 0),
    "w": (1, 2, -3, 0, 0, 0, 0),
    "kw": (1, 2, -3, 0, 0, 0, 0),
    "v": (1, 2, -3, -1, 0, 0, 0),
    "ohm": (1, 2, -3, -2, 0, 0, 0),
    "hz": (0, 0, -1, 0, 0, 0, 0),
}


def verify_dimensional_consistency(
    *,
    check_id: str,
    target: str,
    lhs_expr: str,
    rhs_expr: str,
) -> EvidenceRecord:
    """Check whether two engineering unit expressions share identical SI dimensions."""
    try:
        lhs_vec = _parse_unit_dimensions(lhs_expr)
        rhs_vec = _parse_unit_dimensions(rhs_expr)
        if lhs_vec == rhs_vec:
            return EvidenceRecord(
                check_id=check_id,
                category="dimensional_analysis",
                status=VerificationStatus.VERIFIED,
                target=target,
                summary=f"Dimensions match: [{lhs_expr}] == [{rhs_expr}] (SI={lhs_vec}).",
                details={"lhs_si": lhs_vec, "rhs_si": rhs_vec},
            )
        return EvidenceRecord(
            check_id=check_id,
            category="dimensional_analysis",
            status=VerificationStatus.REFUTED,
            target=target,
            summary=(
                f"Dimensional mismatch: [{lhs_expr}] -> {lhs_vec} != "
                f"[{rhs_expr}] -> {rhs_vec}."
            ),
            details={"lhs_si": lhs_vec, "rhs_si": rhs_vec},
        )
    except Exception as exc:
        return EvidenceRecord(
            check_id=check_id,
            category="dimensional_analysis",
            status=VerificationStatus.INCONCLUSIVE,
            target=target,
            summary=f"Could not parse unit expression for dimensional check: {exc}",
        )


def _parse_unit_dimensions(expr: str) -> tuple[int, int, int, int, int, int, int]:
    normalized = expr.strip().replace("^", "**").replace("·", "*")
    tree = ast.parse(normalized, mode="eval")

    def eval_node(node: ast.AST) -> tuple[int, int, int, int, int, int, int]:
        if isinstance(node, ast.Expression):
            return eval_node(node.body)
        if isinstance(node, ast.Name):
            key = node.id.lower()
            if key not in _SI_UNIT_VECTORS:
                raise ValueError(f"Unknown unit token: {node.id}")
            return _SI_UNIT_VECTORS[key]
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return (0, 0, 0, 0, 0, 0, 0)
        if isinstance(node, ast.BinOp):
            left = eval_node(node.left)
            if isinstance(node.op, ast.Mult):
                right = eval_node(node.right)
                return tuple(a + b for a, b in zip(left, right, strict=True))  # type: ignore[return-value]
            if isinstance(node.op, ast.Div):
                right = eval_node(node.right)
                return tuple(a - b for a, b in zip(left, right, strict=True))  # type: ignore[return-value]
            if isinstance(node.op, ast.Pow):
                exp = _eval_int_const(node.right)
                return tuple(a * exp for a in left)  # type: ignore[return-value]
        raise ValueError(f"Unsupported unit expression construct: {ast.dump(node)}")

    return eval_node(tree)


def _eval_int_const(node: ast.AST) -> int:
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return node.value
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, int)
    ):
        return -node.operand.value
    raise ValueError("Unit exponent must be an integer constant.")


def verify_python_verification_script(
    script_code: str,
    *,
    cwd: Path,
    timeout_sec: int = 30,
    check_id: str = "python_verification_script",
) -> EvidenceRecord:
    """Execute a deterministic Python verification snippet (with SymPy/math) in a subprocess."""
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", script_code],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        stdout_trim = proc.stdout[-4000:] if proc.stdout else ""
        stderr_trim = proc.stderr[-4000:] if proc.stderr else ""
        if proc.returncode == 0:
            return EvidenceRecord(
                check_id=check_id,
                category="execution_check",
                status=VerificationStatus.VERIFIED,
                target=str(cwd),
                summary="Verification script exited with code 0.",
                origin=EvidenceOrigin.SUBPROCESS_VERIFIER,
                exit_code=0,
                details={"stdout": stdout_trim, "stderr": stderr_trim},
            )
        return EvidenceRecord(
            check_id=check_id,
            category="execution_check",
            status=VerificationStatus.REFUTED,
            target=str(cwd),
            summary=f"Verification script failed with exit code {proc.returncode}.",
            origin=EvidenceOrigin.SUBPROCESS_VERIFIER,
            exit_code=proc.returncode,
            details={"stdout": stdout_trim, "stderr": stderr_trim},
        )
    except subprocess.TimeoutExpired:
        return EvidenceRecord(
            check_id=check_id,
            category="execution_check",
            status=VerificationStatus.INCONCLUSIVE,
            target=str(cwd),
            summary=f"Verification script timed out after {timeout_sec}s.",
            origin=EvidenceOrigin.SUBPROCESS_VERIFIER,
        )
    except Exception as exc:
        return EvidenceRecord(
            check_id=check_id,
            category="execution_check",
            status=VerificationStatus.INCONCLUSIVE,
            target=str(cwd),
            summary=f"Verification execution error: {exc}",
            origin=EvidenceOrigin.SUBPROCESS_VERIFIER,
        )
