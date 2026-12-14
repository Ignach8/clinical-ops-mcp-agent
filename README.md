# clinical-ops-mcp-agent

A production-grade reference architecture demonstrating how to safely embed an LLM agent inside a regulated healthcare operations workflow using the **Model Context Protocol (MCP)**, strictly typed tool calling, deterministic clinical rule validation, an explicit **Human-in-the-Loop (HITL)** write gate, a `max_steps=5` circuit breaker, and **Day-2 observability**.

> **Zero Real PHI Notice:** All seeded patients, clinicians, MRN tokens, and schedules in this repository are strictly synthetic and de-identified.

---

## Architecture Overview

A naive LLM agent with direct write access to a clinical database is unacceptable in regulated healthcare operations. This system enforces a hard separation between **probabilistic LLM reasoning** (intake parsing and lookup orchestration) and **deterministic clinical invariants** (SQLAlchemy 2.0 + Pydantic v2 rules + mandatory human approval before any appointment mutation).

```mermaid
flowchart LR
    User["Operations Coordinator / Intake Queue"] -->|"POST /requests/process"| API["FastAPI Service & Trace Middleware (api/)"]
    API --> Orch["Agent FSM Orchestrator (agent/orchestrator.py)\nmax_steps=5 Circuit Breaker"]
    Orch <-->|"Tool-Calling Turns"| LLM["LLM Adapter (agent/llm.py)\nMockLLM / Gemini / OpenAI"]
    Orch <-->|"JSON-RPC 2.0 MCP Client"| MCP["MCP Server (mcp_server/server.py)\nOfficial mcp Python SDK"]

    MCP -->|"Read-Only Tools (readOnlyHint=True)"| SoR["System of Record (core/)\nSQLite + SQLAlchemy 2.0"]
    MCP -->|"propose_schedule_change"| Val["Deterministic Rule Engine\n(core/validators.py)"]
    Val -->|"Passes Rules"| Staging["pending_approvals\nstatus=PENDING_APPROVAL"]
    Val -->|"Violates Rules"| Reject["VALIDATION_REJECTED\n(Structured Rule Codes)"]

    Staging -->|"FSM Transitions to PAUSED_FOR_HITL"| API
    Operator["Human Clinical Coordinator"] -->|"GET /approvals/pending\nPOST /approvals/{id}/approve or /reject"| API
    API -->|"Atomic TOCTOU Re-Validation"| Val
    API -->|"Commit Approved Change"| Appts["appointments + audit_logs"]
    Orch -->|"Structured JSON + Metrics"| Obs["Day-2 Observability\nGET /metrics/summary"]
```

### Key Safety & Engineering Invariants

1. **Strict Read/Write Separation over MCP:** The MCP server exposes three read-only tools (`search_patient_appointments`, `check_clinician_availability`, `get_protocol_constraints`) and one write-proposal tool (`propose_schedule_change`). There is **no direct appointment mutation tool** exposed to the agent.
2. **Deterministic Clinical Rule Engine (`core/validators.py`):** Every schedule proposal is checked deterministically against:
   - Patient & active clinician existence
   - Exact clinician specialty alignment (`SPECIALTY_MATCH`)
   - Clinic working days & hours (`WITHIN_WORKING_HOURS`)
   - Protocol-specific allowed durations, lead times, and advance horizons (`VALID_TIME_RANGE`, `BOOKING_WINDOW_AND_LEAD_TIME`)
   - Patient referral authorization & clinician referral acceptance (`REFERRAL_AUTHORIZATION`)
   - Zero clinician or patient double-booking (`NO_CLINICIAN_DOUBLE_BOOKING`, `NO_PATIENT_DOUBLE_BOOKING`)
3. **Explicit Finite State Machine + Circuit Breaker (`agent/orchestrator.py`):** Transitions explicitly through `INIT -> THINKING -> EXECUTING_TOOL -> PAUSED_FOR_HITL | COMPLETED | CIRCUIT_BREAKER_OPEN`. A hard `max_steps=5` circuit breaker halts runaway loops and emits a `CIRCUIT_BREAKER_TRIPPED` audit record.
4. **Atomic TOCTOU Re-Validation on Commit (`core/service.py`):** When a human approves a proposal (`POST /approvals/{id}/approve`), deterministic rules re-run inside the commit transaction. Competing bookings fail safely with HTTP `409 Conflict` (`CONFLICT_ON_COMMIT`) and persist an `APPROVAL_CONFLICT` audit entry.
5. **Day-2 Observability (`core/observability.py` & `GET /metrics/summary`):** Emits single-line structured JSON logs per request capturing `trace_id`, `tool_calls_count`, `latency_ms`, `input_tokens`, `output_tokens`, `estimated_cost_usd`, and `outcome_status`.

---

## Repository Layout

```text
clinical-ops-mcp-agent/
├── .github/workflows/ci.yml              # GitHub Actions CI: ruff, mypy, pytest (Python 3.11 & 3.12)
├── docs/adr/
│   ├── 001-deterministic-rules-vs-llm-reasoning.md
│   └── 002-human-in-the-loop-write-gate.md
├── core/
│   ├── config.py                         # Pydantic Settings & token rate cards
│   ├── models.py                         # SQLAlchemy 2.0 ORM (patients, clinicians, appointments, pending_approvals, audit_logs, request_telemetry)
│   ├── schemas.py                        # Pydantic v2 domain, tool, HITL, and metrics contracts
│   ├── database.py                       # Engine, SQLite FK pragma, transactional session_scope
│   ├── validators.py                     # Pure deterministic clinical scheduling & protocol rules
│   ├── service.py                        # Transactional reads, proposal staging, TOCTOU-safe approve/reject
│   ├── observability.py                  # Structured JSON logging & Day-2 metrics aggregator
│   └── seed.py                           # De-identified synthetic data generator
├── mcp_server/
│   ├── server.py                         # Official `mcp` Python SDK server (4 typed tools)
│   └── client.py                         # Async MCP ClientSession gateway (JSON-RPC 2.0)
├── agent/
│   ├── state.py                          # Explicit FSM states, tool calls, and run result models
│   ├── llm.py                            # MockLLMProvider, GeminiLLMProvider, OpenAILLMProvider
│   └── orchestrator.py                   # Explicit FSM loop, max_steps=5 circuit breaker, HITL pause
├── api/
│   ├── app.py                            # FastAPI app factory, lifespan seeding, trace middleware
│   ├── routes.py                         # REST endpoints for requests, HITL approvals, metrics, health
│   └── schemas.py                        # HTTP request/response Pydantic contracts
├── tests/                                # Unit, MCP protocol, FSM circuit-breaker, and E2E API tests
└── pyproject.toml
```

---

## Quickstart

### 1. Install Dependencies

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1

pip install -e ".[dev]"
```

### 2. Seed Synthetic Database (Optional — Auto-Seeds on API Startup)

```bash
python -m core.seed
```

### 3. Run the FastAPI Service (Offline Deterministic Mode by Default)

```bash
# Default: MOCK_LLM=true (zero external API calls required)
uvicorn api.app:app --reload --port 8000
```

To enable a live LLM provider instead of offline mock mode:

```bash
# Google Gemini
export MOCK_LLM=false
export GEMINI_API_KEY="your-gemini-key"

# Or OpenAI
export MOCK_LLM=false
export OPENAI_API_KEY="your-openai-key"

uvicorn api.app:app --port 8000
```

### 4. Walk Through the End-to-End HITL Workflow

```bash
# 1) Submit an unstructured clinical reschedule request
curl -s -X POST http://localhost:8000/requests/process \
  -H "Content-Type: application/json" \
  -d '{"request_text": "Reschedule PAT-1001 cardiology appointment APT-5001 to next open slot with CLN-201"}' | jq

# -> Returns outcome_status="PENDING_HUMAN_APPROVAL", final_state="PAUSED_FOR_HITL", and an approval_id (e.g., APR-XXXXXXXXXX)

# 2) Inspect the pending Human-in-the-Loop approval queue
curl -s http://localhost:8000/approvals/pending | jq

# 3) Explicitly approve (or POST .../reject) to atomically commit after TOCTOU re-validation
curl -s -X POST http://localhost:8000/approvals/APR-XXXXXXXXXX/approve \
  -H "Content-Type: application/json" \
  -d '{"reviewer_id": "nurse-coord-01", "comment": "Confirmed slot with patient."}' | jq

# 4) Inspect Day-2 observability metrics
curl -s http://localhost:8000/metrics/summary | jq
```

### 5. Run the Standalone MCP Server

The MCP server can also be attached directly to any MCP-compatible host over `stdio` or `streamable-http`:

```bash
python -m mcp_server.server --transport stdio
# or
python -m mcp_server.server --transport streamable-http
```

### 6. Run Quality Gates (`ruff`, `mypy`, `pytest`)

```bash
ruff check core mcp_server agent api tests
mypy core mcp_server agent api tests
pytest -v
```

---

## Business Impact & Unit Economics

Modelled for an outpatient specialty scheduling & referral operations desk handling **1,000 unstructured intake requests per week** using flash-class models (`gemini-2.5-flash` / `gpt-4o-mini` at $0.15 per 1M input tokens and $0.60 per 1M output tokens, averaging ~3,200 input tokens and ~450 output tokens across a 3-step tool-calling trace):

| Operational KPI | Manual Baseline (No Agent) | Naive Autonomous Agent | `clinical-ops-mcp-agent` (Hybrid HITL) | Impact |
| --- | --- | --- | --- | --- |
| **Coordinator Handle Time / Request** | 6.5 min (manual EHR + protocol lookup) | 0.1 min (unreviewed) | **0.9 min** (1-click review of pre-validated proposal) | **-86% cycle time** (~93 hrs saved / 1,000 requests) |
| **Double-Booking & Specialty Mismatch Rate** | ~2.4% manual transcription errors | ~4-8% LLM hallucination risk | **0.0%** (enforced deterministically pre-stage & at TOCTOU commit) | **Eliminates hard scheduling defects** |
| **Unauthorized Autonomous Mutations** | 0% | High (unbounded direct DB writes) | **0%** (no write tool in MCP; mandatory `PAUSED_FOR_HITL` gate) | **Audit-ready clinical governance** |
| **Runaway Loop / Cost Spike Risk** | N/A | Unbounded retries | **Capped at `max_steps=5`** (`CIRCUIT_BREAKER_OPEN`) | **Predictable tail latency & spend** |
| **Estimated LLM Cost / 1,000 Requests** | $0 (~$3,250 coordinator labor @ $30/hr) | Unbounded on retries | **~$0.75 / 1,000 requests** (plus ~$450 HITL review labor) | **>4,000x ROI vs. manual lookup labor** |

---

## Architecture Decision Records

- [ADR-001: Separation of Deterministic Clinical Rules vs. Non-Deterministic LLM Reasoning](docs/adr/001-deterministic-rules-vs-llm-reasoning.md)
- [ADR-002: Human-in-the-Loop (HITL) Write Gate and Atomic TOCTOU Re-Validation](docs/adr/002-human-in-the-loop-write-gate.md)
