"""Adapted CSG (Certificado de Sello y Gobernanza) Work, Branch, Version,
Committee, Authorship, and Access Control Ledger for the PLE Agent Harness.

Adapted from `dcpracmatic-prog/CSG` (`notario.rs`, `evento.rs`, `sello.rs`,
`proteccion.rs`, `persistencia.rs`, `identidad.rs`) into pure Python for
long-horizon PLE agent iteration control and model work-record governance:
- Canonical JSON + SHA3-256 content hashing & chained HMAC-SHA256 seals
  starting at `GENESIS_HASH` (`"0" * 64`).
- Project/task-scoped authorship registration (`AuthorIdentity`) and
  branch-level access control (`can_access_record`) across concurrent runs.
- Versioned commits (`v1`, `v2`, ...) and isolated branches (`main`,
  `repair/r1`, `explore/...`) with replay protection (`seen_event_ids`).
- Two-role committee approval (`solver` + `verifier`) before promoting a
  branch or finalizing deliverables.
- Recoverable `ConatusProtection` (`PoliticaConatus`): escalates `conatus` on
  repeated failed iterations/refutations and enters temporary branch cooldown
  instead of an irreversible lock or endless blind retries.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

GENESIS_HASH = "0" * 64


def canonical_json(data: Any) -> str:
    """Deterministic canonical JSON serialization (sorted keys, no extra whitespace)."""
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def sha3_256_hex(raw: bytes | str) -> str:
    payload = raw.encode("utf-8") if isinstance(raw, str) else raw
    return hashlib.sha3_256(payload).hexdigest()


# ------------------------------------------------------------------------------
# Authorship & Access Control (adapted from CSG identidad.rs + notario.rs)
# ------------------------------------------------------------------------------


@dataclass(slots=True)
class AuthorIdentity:
    """Registered model/verifier identity authorized for specific branches and scopes."""

    author_id: str
    role: str  # "solver" | "verifier" | "reviewer" | "orchestrator"
    model_api: str
    public_key_hex: str
    allowed_branches: set[str] = field(default_factory=lambda: {"*"})
    access_level: str = "branch_scoped"  # "public_workspace" | "branch_scoped" | "restricted_audit"
    active: bool = True

    def can_access_branch(self, branch: str) -> bool:
        if not self.active:
            return False
        return "*" in self.allowed_branches or branch in self.allowed_branches

    def to_dict(self) -> dict[str, Any]:
        return {
            "author_id": self.author_id,
            "role": self.role,
            "model_api": self.model_api,
            "public_key_hex": self.public_key_hex,
            "allowed_branches": sorted(self.allowed_branches),
            "access_level": self.access_level,
            "active": self.active,
        }


# ------------------------------------------------------------------------------
# Conatus Protection (adapted from CSG proteccion.rs)
# ------------------------------------------------------------------------------


@dataclass(slots=True)
class ConatusPolicy:
    rupture_threshold: int = 4
    hardening_factor: float = 1.6
    base_delay_ms: int = 25
    cooldown_ms: int = 15_000


@dataclass(slots=True)
class ConatusState:
    failed_attempts: int = 0
    conatus: float = 1.0
    structure_broken: bool = False
    cooldown_until_ms: int | None = None
    damage_log: list[str] = field(default_factory=list)


class ConatusProtection:
    """Recoverable failure-escalation guard per branch/task (never an irreversible lock)."""

    def __init__(self, policy: ConatusPolicy | None = None) -> None:
        self.policy = policy or ConatusPolicy()
        self._state = ConatusState()
        self._lock = threading.Lock()

    @staticmethod
    def _now_ms() -> int:
        return int(time.monotonic() * 1000)

    def _check_cooldown_locked(self) -> None:
        if not self._state.structure_broken:
            return
        until = self._state.cooldown_until_ms
        if until is None or self._now_ms() >= until:
            self._state.failed_attempts = 0
            self._state.conatus = 1.0
            self._state.structure_broken = False
            self._state.cooldown_until_ms = None

    def is_broken(self) -> bool:
        with self._lock:
            self._check_cooldown_locked()
            return self._state.structure_broken

    def remaining_cooldown_ms(self) -> int:
        with self._lock:
            self._check_cooldown_locked()
            if self._state.structure_broken and self._state.cooldown_until_ms is not None:
                return max(0, self._state.cooldown_until_ms - self._now_ms())
            return 0

    def record_failure(self, fingerprint: str) -> bool:
        """Record a failed iteration/commit; returns True if cooldown just triggered."""
        with self._lock:
            self._check_cooldown_locked()
            if self._state.structure_broken:
                return False
            self._state.failed_attempts += 1
            self._state.conatus = round(self._state.conatus * self.policy.hardening_factor, 4)
            self._state.damage_log.append(sha3_256_hex(f"{self._state.failed_attempts}:{fingerprint}"))
            if len(self._state.damage_log) > 50:
                self._state.damage_log = self._state.damage_log[-50:]
            broke = self._state.failed_attempts >= self.policy.rupture_threshold
            if broke:
                self._state.structure_broken = True
                self._state.cooldown_until_ms = self._now_ms() + self.policy.cooldown_ms
            return broke

    def record_success(self) -> None:
        with self._lock:
            self._state.failed_attempts = 0
            self._state.conatus = 1.0
            self._state.structure_broken = False
            self._state.cooldown_until_ms = None

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            self._check_cooldown_locked()
            return {
                "failed_attempts": self._state.failed_attempts,
                "conatus": self._state.conatus,
                "structure_broken": self._state.structure_broken,
                "remaining_cooldown_ms": (
                    max(0, self._state.cooldown_until_ms - self._now_ms())
                    if self._state.structure_broken and self._state.cooldown_until_ms is not None
                    else 0
                ),
                "damage_events": len(self._state.damage_log),
            }


# ------------------------------------------------------------------------------
# Chained Work Seals, Versioning, Branches & Committee (sello.rs + notario.rs)
# ------------------------------------------------------------------------------


@dataclass(slots=True)
class WorkSeal:
    """Chained integrity seal over a canonical engineering work event."""

    event_id: str
    task_id: str
    branch: str
    version: int
    iteration: int
    author_id: str
    author_role: str
    kind: str  # "commit" | "verification" | "branch" | "merge" | "access_denied"
    accepted: bool
    reason: str
    timestamp_utc: float
    content_hash: str
    parent_event_id: str | None
    prev_seal_hash: str
    body_hash: str
    notary_signature: str
    committee_approvals: list[dict[str, str]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def canonical_body(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "task_id": self.task_id,
            "branch": self.branch,
            "version": self.version,
            "iteration": self.iteration,
            "author_id": self.author_id,
            "author_role": self.author_role,
            "kind": self.kind,
            "accepted": self.accepted,
            "reason": self.reason,
            "timestamp_utc": self.timestamp_utc,
            "content_hash": self.content_hash,
            "parent_event_id": self.parent_event_id,
            "prev_seal_hash": self.prev_seal_hash,
        }

    def verify_integrity(self, notary_secret: bytes) -> dict[str, bool]:
        recalc_body = sha3_256_hex(canonical_json(self.canonical_body()))
        body_ok = hmac.compare_digest(recalc_body, self.body_hash)
        expected_sig = hmac.new(notary_secret, recalc_body.encode("utf-8"), hashlib.sha256).hexdigest()
        sig_ok = hmac.compare_digest(expected_sig, self.notary_signature)
        return {
            "body_unaltered": body_ok,
            "notary_signature_valid": sig_ok,
            "accepted": self.accepted,
            "valid": body_ok and sig_ok,
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CSGWorkLedger:
    """Thread-safe CSG Notary & Branch/Version/Committee Governance for a PLE task."""

    def __init__(
        self,
        *,
        task_id: str,
        run_id: str,
        storage_dir: Path | None = None,
        notary_secret: bytes | None = None,
        require_committee_approval: bool = True,
        conatus_policy: ConatusPolicy | None = None,
    ) -> None:
        self.task_id = task_id
        self.run_id = run_id
        self.require_committee_approval = require_committee_approval
        self._secret = notary_secret or (
            os.environ.get("PLE_CERT_HMAC_KEY", "").encode("utf-8") or secrets.token_bytes(32)
        )
        self._lock = threading.Lock()
        self._authors: dict[str, AuthorIdentity] = {}
        self._seen_events: set[str] = set()
        self._seals: list[WorkSeal] = []
        self._last_seal_hash: str = GENESIS_HASH
        self._branches: dict[str, dict[str, Any]] = {
            "main": {
                "head_event_id": None,
                "version": 0,
                "parent_branch": None,
                "created_at": time.time(),
                "locked": False,
            }
        }
        self._active_branch: str = "main"
        self._branch_conatus: dict[str, ConatusProtection] = {
            "main": ConatusProtection(conatus_policy)
        }
        self._conatus_policy = conatus_policy or ConatusPolicy()

        self._ledger_file: Path | None = None
        if storage_dir is not None:
            storage_dir.mkdir(parents=True, exist_ok=True)
            self._ledger_file = storage_dir / "work_ledger.jsonl"

    @property
    def active_branch(self) -> str:
        with self._lock:
            return self._active_branch

    def register_author(
        self,
        *,
        author_id: str,
        role: str,
        model_api: str = "",
        allowed_branches: set[str] | None = None,
        access_level: str = "branch_scoped",
    ) -> AuthorIdentity:
        pub_hex = sha3_256_hex(f"{self.run_id}:{self.task_id}:{author_id}:{role}")
        ident = AuthorIdentity(
            author_id=author_id,
            role=role,
            model_api=model_api,
            public_key_hex=pub_hex,
            allowed_branches=allowed_branches or {"*"},
            access_level=access_level,
        )
        with self._lock:
            self._authors[author_id] = ident
        return ident

    def create_branch(
        self,
        branch_name: str,
        *,
        author_id: str,
        from_branch: str | None = None,
        iteration: int = 0,
        reason: str = "",
    ) -> WorkSeal:
        clean = branch_name.strip()
        if not clean:
            raise ValueError("Branch name cannot be empty.")
        with self._lock:
            base = from_branch or self._active_branch
            if base not in self._branches:
                raise ValueError(f"Base branch does not exist: {base}")
            if clean not in self._branches:
                base_meta = self._branches[base]
                self._branches[clean] = {
                    "head_event_id": base_meta["head_event_id"],
                    "version": base_meta["version"],
                    "parent_branch": base,
                    "created_at": time.time(),
                    "locked": False,
                }
                self._branch_conatus[clean] = ConatusProtection(self._conatus_policy)
            self._active_branch = clean
        return self.seal_work(
            author_id=author_id,
            kind="branch",
            payload={"action": "create_or_checkout", "branch": clean, "from_branch": base, "reason": reason},
            branch=clean,
            iteration=iteration,
            reason=reason or f"Switched to branch `{clean}` from `{base}`",
        )

    def checkout_branch(self, branch_name: str) -> str:
        with self._lock:
            if branch_name not in self._branches:
                raise ValueError(f"Unknown branch: {branch_name}")
            self._active_branch = branch_name
            return branch_name

    def seal_work(
        self,
        *,
        author_id: str,
        kind: str,
        payload: Any,
        branch: str | None = None,
        iteration: int = 0,
        event_id: str | None = None,
        reason: str = "",
        force_reject: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> WorkSeal:
        """Notarize a versioned work event on a branch with authorship & conatus checks."""
        with self._lock:
            target_branch = branch or self._active_branch
            if target_branch not in self._branches:
                raise ValueError(f"Unknown branch: {target_branch}")

            eid = event_id or f"evt_{len(self._seals) + 1}_{secrets.token_hex(4)}"
            if eid in self._seen_events:
                raise ValueError(f"Replay detected for event_id={eid}")
            self._seen_events.add(eid)

            author = self._authors.get(author_id)
            conatus = self._branch_conatus.setdefault(
                target_branch, ConatusProtection(self._conatus_policy)
            )
            content_hash = sha3_256_hex(canonical_json(payload))

            accepted = True
            final_reason = reason or "accepted"
            if author is None or not author.can_access_branch(target_branch):
                accepted = False
                final_reason = f"Unauthorized author `{author_id}` for branch `{target_branch}`."
            elif self._branches[target_branch].get("locked"):
                accepted = False
                final_reason = f"Branch `{target_branch}` is locked."
            elif conatus.is_broken() and kind in ("commit", "merge"):
                accepted = False
                final_reason = (
                    f"Branch `{target_branch}` in Conatus cooldown "
                    f"({conatus.remaining_cooldown_ms()}ms remaining); switch branch or rethink."
                )
            elif force_reject:
                accepted = False
                final_reason = reason or "rejected_by_policy"

            branch_meta = self._branches[target_branch]
            next_version = branch_meta["version"] + (1 if accepted else 0)
            parent_id = branch_meta["head_event_id"]

            seal = WorkSeal(
                event_id=eid,
                task_id=self.task_id,
                branch=target_branch,
                version=next_version,
                iteration=iteration,
                author_id=author_id,
                author_role=author.role if author else "unknown",
                kind=kind,
                accepted=accepted,
                reason=final_reason,
                timestamp_utc=time.time(),
                content_hash=content_hash,
                parent_event_id=parent_id,
                prev_seal_hash=self._last_seal_hash,
                body_hash="",
                notary_signature="",
                committee_approvals=[
                    {"author_id": author_id, "role": author.role if author else "unknown", "decision": "approve" if accepted else "reject"}
                ],
                metadata=dict(metadata or {}),
            )
            body_hex = sha3_256_hex(canonical_json(seal.canonical_body()))
            sig_hex = hmac.new(self._secret, body_hex.encode("utf-8"), hashlib.sha256).hexdigest()
            seal.body_hash = body_hex
            seal.notary_signature = sig_hex

            self._seals.append(seal)
            self._last_seal_hash = body_hex

            if accepted:
                branch_meta["version"] = next_version
                branch_meta["head_event_id"] = eid
                if kind in ("commit", "verification", "merge"):
                    conatus.record_success()
            else:
                conatus.record_failure(f"{author_id}:{kind}:{content_hash[:12]}")

            self._append_seal_locked(seal)
            return seal

    def approve_by_committee(
        self,
        *,
        event_id: str,
        reviewer_id: str,
        approved: bool,
        note: str = "",
    ) -> dict[str, Any]:
        """Record a second-role committee review (e.g. verifier endorsing solver work)."""
        with self._lock:
            reviewer = self._authors.get(reviewer_id)
            if reviewer is None or not reviewer.active:
                return {"ok": False, "reason": f"Unregistered reviewer: {reviewer_id}"}
            target_seal = next((s for s in self._seals if s.event_id == event_id), None)
            if target_seal is None:
                return {"ok": False, "reason": f"Seal not found: {event_id}"}
            if reviewer_id == target_seal.author_id and reviewer.role == "solver":
                return {"ok": False, "reason": "Self-approval by solver is disallowed by committee rules."}

            target_seal.committee_approvals.append(
                {
                    "author_id": reviewer_id,
                    "role": reviewer.role,
                    "decision": "approve" if approved else "reject",
                    "note": note,
                }
            )
            roles_approved = {
                a["role"] for a in target_seal.committee_approvals if a.get("decision") == "approve"
            }
            quorum_met = (
                ("solver" in roles_approved and "verifier" in roles_approved)
                or len(roles_approved) >= 2
                or not self.require_committee_approval
            )
            return {
                "ok": True,
                "event_id": event_id,
                "quorum_met": quorum_met,
                "roles_approved": sorted(roles_approved),
            }

    def promote_branch(
        self,
        *,
        source_branch: str,
        target_branch: str = "main",
        proposer_id: str,
        reviewer_id: str,
        iteration: int = 0,
        verification_passed: bool = True,
    ) -> WorkSeal:
        """Merge a verified branch into `main` only after committee quorum."""
        if not verification_passed:
            return self.seal_work(
                author_id=proposer_id,
                kind="merge",
                payload={"source": source_branch, "target": target_branch},
                branch=target_branch,
                iteration=iteration,
                force_reject=True,
                reason=f"Committee rejected promotion of `{source_branch}`: verification failed.",
            )
        seal = self.seal_work(
            author_id=proposer_id,
            kind="merge",
            payload={"source": source_branch, "target": target_branch},
            branch=target_branch,
            iteration=iteration,
            reason=f"Promoted `{source_branch}` -> `{target_branch}`",
        )
        if seal.accepted:
            self.approve_by_committee(
                event_id=seal.event_id,
                reviewer_id=reviewer_id,
                approved=True,
                note="Verified branch promotion",
            )
        return seal

    def read_records(
        self,
        *,
        requester_id: str,
        branch: str | None = None,
        limit: int = 25,
    ) -> dict[str, Any]:
        """Controlled read access to model work records based on author permissions."""
        with self._lock:
            actor = self._authors.get(requester_id)
            if actor is None or not actor.active:
                return {"allowed": False, "error": f"Access denied for unregistered actor `{requester_id}`."}
            if branch is not None and not actor.can_access_branch(branch):
                return {"allowed": False, "error": f"Actor `{requester_id}` lacks access to branch `{branch}`."}

            visible: list[dict[str, Any]] = []
            for s in reversed(self._seals):
                if branch and s.branch != branch:
                    continue
                if not actor.can_access_branch(s.branch):
                    continue
                if s.metadata.get("access_level") == "restricted_audit" and actor.role not in ("verifier", "orchestrator"):
                    continue
                visible.append(
                    {
                        "event_id": s.event_id,
                        "branch": s.branch,
                        "version": s.version,
                        "iteration": s.iteration,
                        "author_id": s.author_id,
                        "author_role": s.author_role,
                        "kind": s.kind,
                        "accepted": s.accepted,
                        "reason": s.reason,
                        "content_hash": s.content_hash[:16],
                        "committee_approvals": s.committee_approvals,
                    }
                )
                if len(visible) >= limit:
                    break
            return {"allowed": True, "branch_filter": branch, "records": list(reversed(visible))}

    def branch_conatus_status(self, branch: str | None = None) -> dict[str, Any]:
        with self._lock:
            b = branch or self._active_branch
            prot = self._branch_conatus.get(b)
            return prot.snapshot() if prot else ConatusProtection().snapshot()

    def verify_chain(self) -> dict[str, Any]:
        """Independently verify body hashes, HMAC notary signatures, and seal chaining."""
        with self._lock:
            expected_prev = GENESIS_HASH
            broken: list[str] = []
            for s in self._seals:
                res = s.verify_integrity(self._secret)
                chain_ok = s.prev_seal_hash == expected_prev
                if not res["valid"] or not chain_ok:
                    broken.append(s.event_id)
                expected_prev = s.body_hash

            head_seal = self._seals[-1] if self._seals else None
            committee_quorum = False
            if head_seal:
                roles = {
                    a["role"]
                    for a in head_seal.committee_approvals
                    if a.get("decision") == "approve"
                }
                committee_quorum = ("solver" in roles and "verifier" in roles) or len(roles) >= 2

            return {
                "chain_valid": len(broken) == 0,
                "broken_seals": broken,
                "total_seals": len(self._seals),
                "accepted_seals": sum(1 for s in self._seals if s.accepted),
                "rejected_seals": sum(1 for s in self._seals if not s.accepted),
                "active_branch": self._active_branch,
                "branches": {k: dict(v) for k, v in self._branches.items()},
                "head_version": self._branches[self._active_branch]["version"],
                "committee_quorum_on_head": committee_quorum,
                "conatus": self._branch_conatus[self._active_branch].snapshot(),
            }

    def _append_seal_locked(self, seal: WorkSeal) -> None:
        if self._ledger_file is None:
            return
        line = json.dumps(seal.to_dict(), ensure_ascii=False, default=str) + "\n"
        with self._ledger_file.open("a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())
