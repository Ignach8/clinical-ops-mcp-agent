"""HTTP endpoints for agent orchestration, HITL approvals, and Day-2 telemetry."""

from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Body, HTTPException, Query, Request, status
from sqlalchemy.orm import Session, sessionmaker

from agent.orchestrator import ClinicalOpsOrchestrator
from api.schemas import (
    HealthResponse,
    PendingApprovalListResponse,
    ProcessRequestInput,
    ProcessRequestResponse,
    RequestTelemetryView,
)
from core import observability, service
from core.config import Settings
from core.database import session_scope
from core.schemas import (
    ApprovalDecisionInput,
    ApprovalDecisionOutput,
    ApprovalStatus,
    MetricsSummaryResponse,
)

router = APIRouter()


def _get_session_factory(request: Request) -> sessionmaker[Session]:
    factory: sessionmaker[Session] = request.app.state.session_factory
    return factory


def _get_orchestrator(request: Request) -> ClinicalOpsOrchestrator:
    orchestrator: ClinicalOpsOrchestrator = request.app.state.orchestrator
    return orchestrator


def _get_settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


def _get_reference_now(request: Request) -> datetime | None:
    ref_now: datetime | None = getattr(request.app.state, "reference_now", None)
    return ref_now


@router.get("/health", response_model=HealthResponse, tags=["operations"])
async def health_check(request: Request) -> HealthResponse:
    """Liveness and safety posture check."""
    settings = _get_settings(request)
    return HealthResponse(
        status="ok",
        mock_llm=settings.mock_llm,
        agent_max_steps=settings.agent_max_steps,
    )


@router.post(
    "/requests/process",
    response_model=ProcessRequestResponse,
    tags=["agent"],
)
async def process_clinical_request(
    payload: ProcessRequestInput,
    request: Request,
) -> ProcessRequestResponse:
    """Process an unstructured clinical ops request through the MCP-backed agent FSM.

    Read-only inquiries complete immediately; any state-changing proposal pauses
    in `PAUSED_FOR_HITL` and returns an `approval_id` for explicit human sign-off.
    """
    orchestrator = _get_orchestrator(request)
    trace_id: str | None = getattr(request.state, "trace_id", None)
    result = await orchestrator.process_request(
        payload.request_text,
        patient_id_hint=payload.patient_id_hint,
        trace_id=trace_id,
    )
    return ProcessRequestResponse(
        trace_id=result.trace_id,
        final_state=result.final_state,
        outcome_status=result.outcome_status,
        summary=result.summary,
        requires_human_approval=result.requires_human_approval,
        approval_id=result.approval_id,
        proposed_change=result.proposed_change,
        validation_errors=result.validation_errors,
        telemetry=RequestTelemetryView(
            model_name=result.model_name,
            steps_taken=result.steps_taken,
            tool_calls_count=result.tool_calls_count,
            latency_ms=result.latency_ms,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            estimated_cost_usd=result.estimated_cost_usd,
        ),
        state_transitions=result.state_transitions,
        steps=result.steps,
    )


@router.get(
    "/approvals/pending",
    response_model=PendingApprovalListResponse,
    tags=["hitl-approvals"],
)
async def get_pending_approvals(
    request: Request,
    include_all: bool = Query(
        default=False,
        description="If true, returns all historical proposals across all statuses.",
    ),
) -> PendingApprovalListResponse:
    """List staged write proposals awaiting human coordinator confirmation."""
    factory = _get_session_factory(request)
    status_filter = None if include_all else ApprovalStatus.PENDING_APPROVAL
    with session_scope(factory) as session:
        items = service.list_pending_approvals(session, status_filter=status_filter)
    return PendingApprovalListResponse(count=len(items), items=items)


@router.post(
    "/approvals/{approval_id}/approve",
    response_model=ApprovalDecisionOutput,
    tags=["hitl-approvals"],
)
async def approve_pending_change(
    approval_id: str,
    request: Request,
    decision: ApprovalDecisionInput | None = Body(default=None),
) -> ApprovalDecisionOutput:
    """Approve a staged proposal and atomically commit it after TOCTOU re-validation."""
    factory = _get_session_factory(request)
    ref_now = _get_reference_now(request)
    effective_decision = decision or ApprovalDecisionInput()

    try:
        with session_scope(factory) as session:
            result = service.approve_proposal(
                session,
                approval_id,
                effective_decision,
                reference_now=ref_now,
            )
    except service.ApprovalNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except service.ApprovalStateError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    if result.status == ApprovalStatus.CONFLICT_ON_COMMIT:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "approval_id": result.approval_id,
                "status": result.status.value,
                "message": result.message,
                "violations": (
                    [v.model_dump() for v in result.validation.violations]
                    if result.validation
                    else []
                ),
            },
        )
    return result


@router.post(
    "/approvals/{approval_id}/reject",
    response_model=ApprovalDecisionOutput,
    tags=["hitl-approvals"],
)
async def reject_pending_change(
    approval_id: str,
    request: Request,
    decision: ApprovalDecisionInput | None = Body(default=None),
) -> ApprovalDecisionOutput:
    """Reject a staged proposal without mutating any committed appointment."""
    factory = _get_session_factory(request)
    effective_decision = decision or ApprovalDecisionInput()

    try:
        with session_scope(factory) as session:
            return service.reject_proposal(session, approval_id, effective_decision)
    except service.ApprovalNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except service.ApprovalStateError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.get(
    "/metrics/summary",
    response_model=MetricsSummaryResponse,
    tags=["observability"],
)
async def get_metrics_summary(request: Request) -> MetricsSummaryResponse:
    """Return aggregated Day-2 latency, token usage, cost, and HITL outcome metrics."""
    factory = _get_session_factory(request)
    with session_scope(factory) as session:
        return observability.compute_metrics_summary(session)
