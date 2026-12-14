# ADR-001: Separation of Deterministic Clinical Rules vs. Non-Deterministic LLM Reasoning

- **Status:** Accepted
- **Date:** 2026-12-14
- **Deciders:** Clinical Operations Platform Architecture

## Context

Healthcare operations teams process high volumes of unstructured scheduling, rescheduling, cancellation, and specialist referral requests originating from referral faxes, portal messages, and care-coordinator notes. While Large Language Models (LLMs) excel at interpreting unstructured natural language and coordinating multi-step lookups, LLMs are inherently probabilistic and subject to hallucination, drift, and subtle arithmetic or temporal reasoning errors.

Allowing an LLM to enforce clinical scheduling invariants solely via prompt instructions creates unacceptable operational and patient-safety risk (e.g., double-booking clinicians, assigning a patient to the wrong specialty, violating referral authorization policies, or booking outside clinic hours).

## Decision

We enforce a strict architectural boundary between **non-deterministic reasoning** and **deterministic state invariants**:

| Concern | Owner | Mechanism |
| --- | --- | --- |
| Unstructured intake interpretation, entity extraction, and lookup orchestration | **LLM Agent (`agent/`)** | Typed tool calling over MCP (`list_tools` / `call_tool`) inside an explicit FSM |
| Hard clinical scheduling invariants (double-booking, specialty match, working hours, duration, lead time, referral authorization) | **Deterministic System of Record (`core/validators.py`)** | Pure Python + SQLAlchemy 2.0 rules executed inside database transactions |
| Protocol truth & slot availability computation | **MCP Server (`mcp_server/`)** | Read-only MCP tools annotated with `readOnlyHint=True` backed by SQLite |
| Loop safety & runaway cost prevention | **Agent Orchestrator (`agent/orchestrator.py`)** | Hard `max_steps=5` circuit breaker that transitions to `CIRCUIT_BREAKER_OPEN` |

Prompt instructions guide the LLM to produce compliant proposals, but **zero clinical invariants rely on prompt adherence**. Every write proposal is deterministically validated by `validate_schedule_proposal()` before staging and again immediately before commit.

## Consequences

### Positive
- **Zero-trust safety against LLM hallucinations:** Even if a prompt injection or model degradation emits a bogus clinician ID, overlapping slot, or after-hours timestamp, the deterministic validator rejects the proposal with structured rule codes (`NO_CLINICIAN_DOUBLE_BOOKING`, `SPECIALTY_MATCH`, `WITHIN_WORKING_HOURS`, `REFERRAL_AUTHORIZATION`).
- **Offline testability:** Every business rule is unit-tested in milliseconds without calling external LLM APIs.
- **Model portability:** Swapping between Gemini, OpenAI, or `MockLLMProvider` does not change compliance guarantees because policy enforcement lives in deterministic code.

### Trade-offs
- **Slightly higher upfront engineering scope:** Clinical protocols must be modeled explicitly in typed schemas (`ProtocolConstraints`) rather than left as free-text prompt paragraphs.
- **Extra validation round-trip:** When an LLM proposes an invalid slot, it consumes an extra reasoning step to inspect the structured violation and either pick an open slot or report the failure.
