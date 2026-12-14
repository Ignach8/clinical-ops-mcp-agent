"""FastAPI HTTP request and response contract schemas."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from agent.state import AgentFSMState, AgentStepRecord
from core.schemas import OutcomeStatus, PendingApprovalView


class ProcessRequestInput(BaseModel):
    """Unstructured clinical operations request submitted to the agent workflow."""

    request_text: str = Field(
        ...,
        min_length=5,
        max_length=2000,
        description=(
            "Unstructured patient scheduling, rescheduling, cancellation, or clinical "
            "referral request (strictly de-identified, zero real PHI)."
        ),
        examples=[
            "Reschedule PAT-1001 cardiology appointment APT-5001 to next open slot with CLN-201"
        ],
    )
    patient_id_hint: str | None = Field(
        default=None,
        min_length=3,
        max_length=32,
        description="Optional de-identified synthetic patient ID (e.g., PAT-1001).",
    )


class RequestTelemetryView(BaseModel):
    """Per-request telemetry summary embedded in API responses."""

    model_name: str
    steps_taken: int
    tool_calls_count: int
    latency_ms: float
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float


class ProcessRequestResponse(BaseModel):
    """Structured response returned by POST /requests/process."""

    trace_id: str
    final_state: AgentFSMState
    outcome_status: OutcomeStatus
    summary: str
    requires_human_approval: bool
    approval_id: str | None = None
    proposed_change: dict[str, Any] | None = None
    validation_errors: list[dict[str, Any]] = Field(default_factory=list)
    telemetry: RequestTelemetryView
    state_transitions: list[AgentFSMState]
    steps: list[AgentStepRecord]


class PendingApprovalListResponse(BaseModel):
    """Paginated/counted list of staged HITL proposals."""

    count: int
    items: list[PendingApprovalView]


class HealthResponse(BaseModel):
    """Service health and configuration posture summary."""

    status: str
    mock_llm: bool
    agent_max_steps: int
