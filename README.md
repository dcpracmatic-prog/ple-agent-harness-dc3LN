# PLE Agent Harness (Starter Codebase)

Base de código inicial bajo licencia **MIT** para la competencia **Google — Agent Harness on Physical-Engineering’s Last Exam (PLE)**.

Diseñada como un **servidor de harness reproducible y autocontenido** para tareas de ingeniería física de horizonte largo (estructuras, civil, eléctrica y mecánica) en contenedores Debian Bookworm aislados (`2 CPU`, `4 GB RAM`, límite de `6 h` por tarea).

---

## Arquitectura

```text
Evaluator (PLE Kit)
   │  WebSocket UTF-8 JSON + Base64 (<= 8 tareas concurrentes)
   ▼
serve.py (PLEWebSocketServer + PLEProtocolAdapter + ResourceHomeostasisMonitor)
   │  Semaphore(8), perfil cgroup/RAM, validación defensiva, `done`/`error` garantizado
   ▼
harness.py (PLEAgentHarness + CommandSafetyGate + VerifiedCheckpoint + StepPlan)
   │  Bucle: Inspección -> Formulación/Cálculo exacto -> Barrido/Verificación -> Reparación
   ├──► verifiers.py (EvidenceGate + ExactInterval + exhaustive_sweep + Certificate)
   ├──► csg_ledger.py (CSGWorkLedger: ramas, versiones, comité, autoría y ConatusProtection)
   └──► telemetry.py (JSONL + ObservabilityMembrane + perfil cgroup + análisis causal)
```

### Funciones y herramientas adaptadas de los repositorios
Solo se adaptaron capacidades orientadas a mejorar la confiabilidad, precisión numérica, gobernanza de iteraciones y resiliencia de los agentes en PLE:

- **`CSG` → `csg_ledger.py` y `harness.py` (`CSGWorkLedger`, `AuthorIdentity`, `WorkSeal`, `ConatusProtection`, `csg_manage_work`):** gestión de trabajo por ramas (`main`, `explore/...`, `repair/r1`), versionado encadenado con SHA3-256 + HMAC-SHA256 desde `GENESIS_HASH`, control de acceso a registros (`read_records` por autor/rama/auditoría restringida), quórum de comité (`solver` + `verifier`) antes de promover ramas a `main`, y enfriamiento recuperable (`ConatusProtection`) para frenar reintentos ciegos sin bloquear el progreso.
- **`RR-PF` → `verifiers.py` y `harness.py` (`ExactInterval`, `eval_exact_interval`, `verify_interval_containment`):** aritmética racional exacta sobre `fractions.Fraction` e intervalos certificados `[lo, hi]` para `+`, `-`, `*`, `/`, potencias enteras, `sqrt`, `exp` y `log`, propagando tolerancias físicas sin redondeo oculto.
- **`verificacion_formal` → `verifiers.py` y `harness.py` (`verify_exhaustive_expression`, `build_verification_certificate`):** barrido exhaustivo sobre grillas finitas de parámetros con captura de contraejemplo exacto (`exhaustive_check`) y generación de certificado `.certificate.json` (SHA-256 de entregables, obligaciones pendientes y firma HMAC-SHA256 opcional).
- **`Nexus` → `harness.py` y `verifiers.py` (`CommandSafetyGate`, `EvidenceOrigin`, `EvidenceGate`):** compuerta determinista previa a `run_command` para bloquear red externa o comandos destructivos en entorno offline, y distinción estricta entre evidencia ejecutada (`deterministic_runner`/`subprocess_verifier`) y reclamos no atestiguados (`agent_claimed`).
- **`Google-Q-cvcc` → `harness.py` y `telemetry.py` (`VerifiedCheckpoint`, `ObservabilityMembrane`, `ErrorRateDetector`, `AdaptiveRepairController`, `StepPlan`, `classify_ablation_causal_role`):** checkpoints atómicos solo tras verificación, monitoreo de régimen sin veto (`CONFLICTO`/`RUIDOSO`/`INSUFICIENTE`), poda de reparaciones estancadas y análisis causal para ablaciones.
- **`PREDATOR` → `telemetry.py` y `serve.py` (`available_memory_bytes`, `effective_cpu_count`, `get_container_resource_profile`):** lectura jerárquica de cgroups v1/v2 y afinidad de CPU para dimensionar tramas y vigilar RAM disponible en el contenedor.
- **`hbag-spmm` → `telemetry.py` y `serve.py` (`ResourceHomeostasisMonitor`):** índice `TERM_U` + `CV` sobre latencias y presión de memoria para ajustar el ritmo de ejecución en las 8 ranuras concurrentes.
- **`cande` → `verifiers.py` (`conservative_float_bounds`):** redondeo conservador hacia afuera con `math.nextafter` al proyectar cotas exactas `Fraction` a `float`.

---

## Instalación y arranque rápido (`uv`)

```bash
uv sync
export MODEL_API_BASE="https://tu-proxy-o-endpoint/v1"
export MODEL_API_KEY="tu-token-de-entorno"
export PORT=8080
uv run python serve.py --config submission.yaml
```

---

## Ablaciones y análisis para el Writeup

Variables de entorno de ablación sobre las 29 tareas públicas y ≥ 2 modelos:
- `PLE_VERIFICATION_ENABLED=false PLE_ABLATION_TAG=no_evidence_gate`
- `PLE_CSG_ENABLED=false PLE_ABLATION_TAG=no_csg_governance`
- `PLE_CSG_COMMITTEE=false PLE_ABLATION_TAG=no_csg_committee`
- `PLE_OBSERVABILITY_NUDGES=false PLE_ABLATION_TAG=no_observer_nudges`
- `PLE_VERIFIED_CHECKPOINTS=false PLE_ABLATION_TAG=no_checkpoints`
- `PLE_MODEL_API=google-cloud/gemini-2.5-flash PLE_ABLATION_TAG=flash_baseline`

Cada ejecución emite en `artifacts/telemetry/<run_id>/` los archivos `<task_id>.summary.json`, `<task_id>.certificate.json` y `csg_<task_id>/work_ledger.jsonl`, agregables con `telemetry.summarize_ablation_run()`.

