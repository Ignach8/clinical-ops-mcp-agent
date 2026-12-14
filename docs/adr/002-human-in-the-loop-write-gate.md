# ADR-002: Human-in-the-Loop (HITL) Write Gate and Atomic TOCTOU Re-Validation

- **Status:** Accepted
- **Date:** 2026-12-14
- **Deciders:** Clinical Operations Platform Architecture

## Context

In regulated healthcare environments, clinical schedules directly govern patient continuity of care, clinician utilization, and billing/referral compliance. Direct autonomous database writes by an LLM agent introduce high-severity failure modes:

1. **Unintended clinical mutations** from ambiguous patient messages (e.g., cancelling the wrong appointment).
2. **Lack of accountability** when regulators or clinical leads audit who authorized a schedule change.
3. **Time-of-Check to Time-of-Use (TOCTOU) race conditions** when concurrent proposals target the same clinician slot while awaiting human review.

## Decision

We implement a mandatory **two-phase Human-in-the-Loop (HITL) Write Gate**:

1. **No Direct Write Tools in MCP:** The MCP server deliberately omits any `create_appointment`, `update_appointment`, or `delete_appointment` tool. The sole state-changing capability exposed to the agent is `propose_schedule_change`, which validates deterministic rules and writes only to `pending_approvals` with `status="PENDING_APPROVAL"`.
2. **Explicit FSM Pause State (`PAUSED_FOR_HITL`):** As soon as `propose_schedule_change` returns a valid `approval_id`, `ClinicalOpsOrchestrator` immediately halts its loop, transitions to `PAUSED_FOR_HITL`, records telemetry and audit logs, and returns `outcome_status="PENDING_HUMAN_APPROVAL"` along with `approval_id`.
3. **Explicit Operator Confirmation API:** Only an authenticated human workflow calling `POST /approvals/{id}/approve` (or `/reject`) can finalize a proposal. Every decision records `reviewed_by`, `reviewer_comment`, `reviewed_at`, and an immutable entry in `audit_logs` linked by `trace_id`.
4. **Atomic TOCTOU Re-Validation on Commit:** Inside the approval transaction (`core/service.py:approve_proposal`), the deterministic validator re-runs against live database state immediately before writing to `appointments`. If a competing schedule change committed in the interim, the approval transitions cleanly to `CONFLICT_ON_COMMIT`, emits an `APPROVAL_CONFLICT` audit record, and returns HTTP `409 Conflict` without double-booking.

## Consequences

### Positive
- **Eliminates autonomous write blast radius:** The agent accelerates 80-90% of coordination toil (lookup, protocol verification, slot search, proposal drafting) while preserving human clinical authority over every committed change.
- **Complete end-to-end auditability:** Every committed appointment links back via `trace_id` and `approval_id` to the original request, tool invocations, deterministic validation snapshot, and approving operator.
- **Safe concurrency under operator lag:** Human reviewers can take minutes or hours to approve proposals without risking silent double-bookings.

### Trade-offs
- **Not zero-touch end-to-end:** Mutations wait in the pending queue until an operator clicks Approve/Reject, introducing human review latency on write paths (read-only queries still complete synchronously in sub-second time).
- **Queue management operational requirement:** Operations teams need alerting/SLAs on aged `PENDING_APPROVAL` items in production (tracked via `GET /metrics/summary` and `GET /approvals/pending`).
