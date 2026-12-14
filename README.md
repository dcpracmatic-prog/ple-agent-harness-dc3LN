# PLE Agent Harness

Base de código bajo licencia **MIT** (con `taskbridge.py` oficial bajo **Apache-2.0**) para la competencia **Google — Agent Harness on Physical-Engineering’s Last Exam (PLE)**.

Compatible con el protocolo WebSocket v1 de `google-research/ple` (`taskbridge.py`, `exec`, `read_file`, `write_file`, `http` MCP, `log`, `usage`, `cancel`, `done.final_message`, `error.message`, límite de 16 MiB por trama, sin keepalive pings) y con `submission.yaml` plano validado por `kit validate` / `kit check`.

---

## Arquitectura

```text
Evaluator (PLE WebSocket v1, max 16 MiB, <= 8 concurrent requests)
   │  task -> exec / read_file / write_file / http(MCP) / log / usage -> done(final_message)
   ▼
serve.py + taskbridge.py (Apache-2.0)
   │  Streamable-HTTP MCPClient (<server>__<tool> o mcp_find/mcp_call) + wrap-up ~240s
   ▼
harness.py (PLEAgentHarness + TaskBridgeBackend + Streaming OpenAI Client)
   │  Streaming con MODEL_NAME, max_tokens=32000, compactación automática, timeout 1200s
   ├──► verifiers.py (EvidenceGate + ExactInterval + exhaustive_check + Certificate)
   ├──► csg_ledger.py (CSGWorkLedger: ramas, versiones, comité, autoría y ConatusProtection)
   └──► telemetry.py (JSONL + ObservabilityMembrane + perfil cgroup + análisis causal)
```

---

## Licencias y procedencia limpia

- **`taskbridge.py`**: módulo oficial del kit `google-research/ple` bajo licencia **Apache-2.0**.
- **`serve.py`, `harness.py`, `verifiers.py`, `csg_ledger.py`, `telemetry.py`**: código original escrito en Python para este harness bajo licencia **MIT** (sin código AGPL/GPL incluido).

---

## Validación y pruebas

```bash
# Validar formato y correr smoke + MCP check con el kit oficial de PLE:
uv run python -m kit validate .
uv run python -m kit check .

# Correr pruebas unitarias locales del harness:
uv run pytest
```

### Palancas de ablación (variables en `env:` de `submission.yaml` o entorno)
- `PLE_VERIFICATION_ENABLED="false"` (`PLE_ABLATION_TAG="no_evidence_gate"`)
- `PLE_CSG_ENABLED="false"` (`PLE_ABLATION_TAG="no_csg_governance"`)
- `PLE_CSG_COMMITTEE="false"` (`PLE_ABLATION_TAG="no_csg_committee"`)
- `PLE_OBSERVABILITY_NUDGES="false"` (`PLE_ABLATION_TAG="no_observer_nudges"`)
- `PLE_VERIFIED_CHECKPOINTS="false"` (`PLE_ABLATION_TAG="no_checkpoints"`)
- `COMPACT_AT_TOKENS`, `MAX_OUTPUT_TOKENS`, `REASONING_EFFORT`
