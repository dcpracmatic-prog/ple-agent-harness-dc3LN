"""Unit tests for PLE protocol compatibility, submission spec, CSG, and verifiers."""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
from typing import Any

import yaml

from csg_ledger import CSGWorkLedger, ConatusPolicy
from harness import (
    LocalWorkspaceBackend,
    TaskBridgeBackend,
    load_harness_config,
    normalize_model_name,
)
from serve import MCPRegistry
from telemetry import TaskTelemetryTracker, get_container_resource_profile
from verifiers import (
    EvidenceGate,
    EvidenceOrigin,
    EvidenceRecord,
    VerificationStatus,
    evaluate_exact_interval_expr,
    verify_exhaustive_expression,
)


def test_submission_yaml_is_flat_and_valid() -> None:
    raw = yaml.safe_load(Path("submission.yaml").read_text(encoding="utf-8"))
    allowed = {"name", "model_api", "model_base_url", "install", "serve", "env"}
    assert set(raw.keys()).issubset(allowed)
    assert raw["model_api"].startswith("google-cloud/")
    assert raw["serve"]
    for k, v in (raw.get("env") or {}).items():
        assert isinstance(k, str)
        assert isinstance(v, str), f"env.{k} must be a quoted string"


def test_normalize_model_name_strips_gateway_prefix() -> None:
    assert normalize_model_name("google-cloud/gemini-4-hydrogen") == "gemini-4-hydrogen"
    assert normalize_model_name("openai-compatible/my-model") == "my-model"
    assert normalize_model_name("google-cloud/gpt-oss-120b", "gpt-oss-120b") == "gpt-oss-120b"


def test_load_harness_config_reads_flat_submission(tmp_path: Path) -> None:
    sub = tmp_path / "submission.yaml"
    sub.write_text(
        'name: test-harness\nmodel_api: google-cloud/gemini-4-hydrogen\nserve: python serve.py\nenv:\n  PLE_ABLATION_TAG: "smoke"\n',
        encoding="utf-8",
    )
    cfg = load_harness_config(sub)
    assert cfg.submission.name == "test-harness"
    assert cfg.submission.ablation_tag == "smoke"
    assert cfg.model.model_name == "gemini-4-hydrogen"


class _FakeSession:
    def __init__(self) -> None:
        self.workdir = "/app"
        self.limits = {"exec_timeout_sec": 600, "max_output_bytes": 100000}
        self.mcp_servers: list[dict[str, Any]] = [
            {"name": "apps", "url": "http://127.0.0.1:8000/mcp/", "transport": "streamable-http"}
        ]
        self.files: dict[str, bytes] = {"/app/spec.txt": b"beam length = 4.0 m"}
        self.commands: list[str] = []

    async def exec(self, command: str, timeout_sec: int = 120) -> dict[str, Any]:
        self.commands.append(command)
        return {
            "exit_code": 0,
            "output": json.dumps([{"name": "spec.txt", "type": "file", "size_bytes": 19}]),
            "truncated": False,
            "timed_out": False,
        }

    async def read_file(self, path: str) -> bytes:
        return self.files[path]

    async def write_file(self, path: str, data: bytes | str, append: bool = False) -> int:
        raw = data.encode("utf-8") if isinstance(data, str) else data
        self.files[path] = (self.files.get(path, b"") + raw) if append else raw
        return len(self.files[path])

    async def http(
        self,
        url: str,
        method: str = "POST",
        headers: dict[str, str] | None = None,
        body: bytes = b"",
        timeout_sec: int = 120,
    ) -> dict[str, Any]:
        msg = json.loads(body.decode("utf-8") or "{}")
        m = msg.get("method")
        if m == "initialize":
            res = {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}}}
        elif m == "notifications/initialized":
            return {"status": 202, "headers": {}, "body": b"", "truncated": False}
        elif m == "tools/list":
            res = {
                "tools": [
                    {
                        "name": "secret_word",
                        "description": "Returns the word",
                        "inputSchema": {"type": "object", "properties": {}},
                    }
                ]
            }
        elif m == "tools/call":
            res = {"content": [{"type": "text", "text": "MCP-OK"}], "isError": False}
        else:
            res = {}
        payload = json.dumps({"jsonrpc": "2.0", "id": msg.get("id"), "result": res}).encode("utf-8")
        return {
            "status": 200,
            "headers": {"Mcp-Session-Id": "sess-1"},
            "body": payload,
            "truncated": False,
        }


def test_taskbridge_backend_and_mcp_registry(tmp_path: Path) -> None:
    async def _run() -> None:
        sess = _FakeSession()
        backend = TaskBridgeBackend(sess, local_scratch_dir=tmp_path)
        raw = await backend.read_file_bytes("spec.txt", max_bytes=10_000_000)
        assert raw == b"beam length = 4.0 m"
        await backend.write_file_bytes("out/res.txt", b"ok")
        assert sess.files["/app/out/res.txt"] == b"ok"
        listing = await backend.list_dir(".")
        assert listing[0]["name"] == "spec.txt"

        reg = MCPRegistry(sess)  # type: ignore[arg-type]
        tools, _ = await reg.connect()
        assert any(t["name"] == "apps__secret_word" for t in tools)
        out = await reg.call_mcp("apps__secret_word", {})
        assert out == "MCP-OK"

    asyncio.run(_run())


def test_verifiers_csg_and_telemetry(tmp_path: Path) -> None:
    iv = evaluate_exact_interval_expr("a * b", variables={"a": {"value": "10", "err": "0.1"}, "b": "2"})
    assert float(iv.lo) <= 19.8 + 1e-9 and float(iv.hi) >= 20.2 - 1e-9

    ex = verify_exhaustive_expression(
        check_id="k1",
        target="beam",
        domains={"x": [1, 2, 3]},
        condition_expr="x >= 1",
    )
    assert ex.status == VerificationStatus.VERIFIED

    rep = EvidenceGate.evaluate(
        [
            EvidenceRecord(
                check_id="c1",
                category="calc",
                status=VerificationStatus.VERIFIED,
                target="x",
                summary="claim",
                origin=EvidenceOrigin.AGENT_CLAIMED,
            )
        ],
        require_evidence_gate=True,
    )
    assert rep.overall_status == VerificationStatus.INCONCLUSIVE

    csg = CSGWorkLedger(
        task_id="t1",
        run_id="r1",
        storage_dir=tmp_path / "csg",
        conatus_policy=ConatusPolicy(rupture_threshold=2, cooldown_ms=50),
    )
    csg.register_author(author_id="solver", role="solver")
    csg.register_author(author_id="verifier", role="verifier")
    s = csg.seal_work(author_id="solver", kind="commit", payload={"a": 1})
    assert s.accepted
    comm = csg.approve_by_committee(event_id=s.event_id, reviewer_id="verifier", approved=True)
    assert comm["quorum_met"]
    assert csg.verify_chain()["chain_valid"]

    tr = TaskTelemetryTracker(
        run_id="r1",
        task_id="t1",
        ablation_tag="test",
        model_api="google-cloud/gemini-4-hydrogen",
        artifacts_dir=tmp_path / "tel",
    )
    tr.record_llm_call(latency_sec=0.2, prompt_tokens=10, completion_tokens=5, iteration=1)
    summ = tr.finalize(
        status="completed",
        verification_status="verified",
        counts={"verified": 1, "refuted": 0, "inconclusive": 0},
    )
    assert summ.total_tokens == 15
    assert get_container_resource_profile()["effective_cpus"] >= 1
