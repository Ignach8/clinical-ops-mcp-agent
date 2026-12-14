"""Explicit finite-state-machine Agent Orchestrator with HITL pause & circuit breaker.

Architecture guarantees:
1. All clinical data reads and write proposals traverse the typed MCP protocol.
2. Hard `max_steps` (default 5) circuit breaker terminates runaway or degraded loops.
3. Explicit HITL pause state (`PAUSED_FOR_HITL`): immediately halts orchestration
   whenever `propose_schedule_change` creates a `PENDING_APPROVAL` record and returns
   its `approval_id` for human operator confirmation.
4. Full Day-2 observability (structured JSON logs + persisted RequestTelemetry + AuditLog).
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from datetime import UTC, datetime
from typing import Any

from mcp.server import MCPServer
from sqlalchemy.orm import Session, sessionmaker

from agent.llm import LLMProvider
from agent.state import AgentFSMState, AgentRunResult, AgentStepRecord, LLMMessage
from core import service
from core.config import estimate_cost_usd
from core.database import session_scope
from core.observability import configure_structured_logging, emit_request_telemetry
from core.schemas import OutcomeStatus, RequestTelemetryRecord
from mcp_server.client import MCPToolGateway

SYSTEM_PROMPT = """You are a Clinical Operations Coordination Assistant operating inside a
regulated healthcare workflow.

Strict operating rules:
1. NEVER fabricate patient records, clinician schedules, or appointment IDs. Always inspect
   authoritative data using the read-only MCP tools first (`search_patient_appointments`,
   `get_protocol_constraints`, `check_clinician_availability`).
2. You CANNOT directly write or mutate committed clinical appointments. For any scheduling,
   rescheduling, referral booking, or cancellation request, you MUST call
   `propose_schedule_change` with verified parameters.
3. If `propose_schedule_change` returns `VALIDATION_REJECTED`, inspect the deterministic
   rule violations and either select a compliant open slot or clearly report the rule
   failure to the operations coordinator.
4. Keep responses concise, structured, and strictly free of fabricated PHI.
"""


class ClinicalOpsOrchestrator:
    """Explicit state-machine orchestrator coordinating LLM reasoning and MCP tools."""

    def __init__(
        self,
        *,
        mcp_server: MCPServer,
        session_factory: sessionmaker[Session],
        llm_provider: LLMProvider,
        max_steps: int = 5,
        logger: logging.Logger | None = None,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        self._mcp_server = mcp_server
        self._session_factory = session_factory
        self._llm = llm_provider
        self._max_steps = max_steps
        self._logger = logger or configure_structured_logging()

    async def process_request(
        self,
        request_text: str,
        *,
        patient_id_hint: str | None = None,
        trace_id: str | None = None,
    ) -> AgentRunResult:
        """Execute the explicit FSM loop for a single unstructured clinical ops request."""
        active_trace_id = trace_id or f"trc-{uuid.uuid4().hex[:12]}"
        started_perf = time.perf_counter()

        state = AgentFSMState.INIT
        transitions: list[AgentFSMState] = [state]
        steps: list[AgentStepRecord] = []

        def _transition(next_state: AgentFSMState) -> None:
            nonlocal state
            state = next_state
            transitions.append(next_state)

        user_prompt = request_text.strip()
        if patient_id_hint and patient_id_hint.upper() not in user_prompt.upper():
            user_prompt = f"[Patient ID: {patient_id_hint.upper()}] {user_prompt}"

        with session_scope(self._session_factory) as session:
            service.record_audit_event(
                session,
                trace_id=active_trace_id,
                event_type="REQUEST_RECEIVED",
                actor="clinical-ops-api",
                entity_type="request",
                entity_id=active_trace_id,
                outcome_status="IN_PROGRESS",
                details={
                    "request_length_chars": len(user_prompt),
                    "max_steps": self._max_steps,
                    "model_name": self._llm.model_name,
                },
            )

        messages: list[LLMMessage] = [
            LLMMessage(role="system", content=SYSTEM_PROMPT),
            LLMMessage(role="user", content=user_prompt),
        ]

        total_input_tokens = 0
        total_output_tokens = 0
        tool_calls_count = 0
        steps_taken = 0
        model_name = self._llm.model_name

        outcome_status = OutcomeStatus.ERROR
        final_summary = ""
        approval_id: str | None = None
        requires_human_approval = False
        proposed_change: dict[str, Any] | None = None
        last_validation_errors: list[dict[str, Any]] = []

        try:
            async with MCPToolGateway(self._mcp_server) as gateway:
                tool_specs = await gateway.list_tool_specs()

                for step_num in range(1, self._max_steps + 1):
                    steps_taken = step_num
                    _transition(AgentFSMState.THINKING)

                    llm_resp = await self._llm.complete(messages, tool_specs)
                    model_name = llm_resp.model_name
                    total_input_tokens += llm_resp.input_tokens
                    total_output_tokens += llm_resp.output_tokens

                    messages.append(
                        LLMMessage(
                            role="assistant",
                            content=llm_resp.content or "",
                            tool_calls=llm_resp.tool_calls,
                        )
                    )

                    if not llm_resp.tool_calls:
                        final_summary = (
                            llm_resp.content
                            or "Request completed with no further tool actions required."
                        )
                        if last_validation_errors:
                            outcome_status = OutcomeStatus.VALIDATION_REJECTED
                        else:
                            outcome_status = OutcomeStatus.COMPLETED_READ_ONLY
                        steps.append(
                            AgentStepRecord(
                                step_number=step_num,
                                state=AgentFSMState.COMPLETED,
                                summary=final_summary,
                            )
                        )
                        _transition(AgentFSMState.COMPLETED)
                        break

                    _transition(AgentFSMState.EXECUTING_TOOL)
                    paused_for_hitl = False

                    for call in llm_resp.tool_calls:
                        call_args = dict(call.arguments)
                        if call.name == "propose_schedule_change":
                            # Deterministically enforce authoritative trace_id on write proposals
                            call_args["trace_id"] = active_trace_id

                        tool_result = await gateway.call_tool(call.name, call_args)
                        tool_calls_count += 1

                        with session_scope(self._session_factory) as session:
                            service.record_audit_event(
                                session,
                                trace_id=active_trace_id,
                                event_type="TOOL_CALLED",
                                actor="clinical-ops-agent",
                                entity_type="mcp_tool",
                                entity_id=call.name,
                                outcome_status="ERROR" if tool_result.is_error else "OK",
                                details={
                                    "step_number": step_num,
                                    "latency_ms": tool_result.latency_ms,
                                    "is_error": tool_result.is_error,
                                },
                            )

                        steps.append(
                            AgentStepRecord(
                                step_number=step_num,
                                state=AgentFSMState.EXECUTING_TOOL,
                                tool_name=call.name,
                                tool_arguments=call_args,
                                tool_is_error=tool_result.is_error,
                                tool_latency_ms=tool_result.latency_ms,
                                summary=(
                                    f"Called MCP tool '{call.name}' "
                                    f"({'error' if tool_result.is_error else 'ok'})"
                                ),
                            )
                        )

                        messages.append(
                            LLMMessage(
                                role="tool",
                                content=json.dumps(tool_result.payload, default=str),
                                tool_call_id=call.call_id,
                                tool_name=call.name,
                            )
                        )

                        if call.name == "propose_schedule_change" and not tool_result.is_error:
                            proposal_status = tool_result.payload.get("status")
                            if (
                                proposal_status == "PENDING_APPROVAL"
                                and isinstance(tool_result.payload.get("approval_id"), str)
                            ):
                                approval_id = str(tool_result.payload["approval_id"])
                                requires_human_approval = True
                                proposed_change = call_args
                                outcome_status = OutcomeStatus.PENDING_HUMAN_APPROVAL
                                final_summary = str(
                                    tool_result.payload.get(
                                        "message",
                                        f"Proposal {approval_id} staged for human approval.",
                                    )
                                )
                                _transition(AgentFSMState.PAUSED_FOR_HITL)
                                paused_for_hitl = True
                                break
                            if proposal_status == "VALIDATION_REJECTED":
                                validation_block = tool_result.payload.get("validation", {})
                                if isinstance(validation_block, dict):
                                    raw_violations = validation_block.get("violations", [])
                                    if isinstance(raw_violations, list):
                                        last_validation_errors = [
                                            v for v in raw_violations if isinstance(v, dict)
                                        ]

                    if paused_for_hitl:
                        break
                else:
                    # Exhausted max_steps without terminal completion or HITL pause
                    _transition(AgentFSMState.CIRCUIT_BREAKER_OPEN)
                    outcome_status = OutcomeStatus.CIRCUIT_BREAKER_TRIPPED
                    final_summary = (
                        f"Circuit breaker tripped after reaching max_steps={self._max_steps}. "
                        "Escalating request to human operations coordinator without mutating "
                        "clinical schedule state."
                    )
                    with session_scope(self._session_factory) as session:
                        service.record_audit_event(
                            session,
                            trace_id=active_trace_id,
                            event_type="CIRCUIT_BREAKER_TRIPPED",
                            actor="clinical-ops-agent",
                            entity_type="request",
                            entity_id=active_trace_id,
                            outcome_status=OutcomeStatus.CIRCUIT_BREAKER_TRIPPED.value,
                            details={
                                "max_steps": self._max_steps,
                                "tool_calls_count": tool_calls_count,
                            },
                        )

        except Exception as exc:
            _transition(AgentFSMState.FAILED)
            outcome_status = OutcomeStatus.ERROR
            final_summary = f"Orchestration error: {exc}"
            with session_scope(self._session_factory) as session:
                service.record_audit_event(
                    session,
                    trace_id=active_trace_id,
                    event_type="ORCHESTRATION_ERROR",
                    actor="clinical-ops-agent",
                    entity_type="request",
                    entity_id=active_trace_id,
                    outcome_status=OutcomeStatus.ERROR.value,
                    details={"error_type": type(exc).__name__, "message": str(exc)},
                )

        latency_ms = round((time.perf_counter() - started_perf) * 1000.0, 2)
        estimated_cost = estimate_cost_usd(
            model_name,
            total_input_tokens,
            total_output_tokens,
        )

        telemetry = RequestTelemetryRecord(
            timestamp=datetime.now(UTC),
            trace_id=active_trace_id,
            model_name=model_name,
            tool_calls_count=tool_calls_count,
            steps_taken=steps_taken,
            latency_ms=latency_ms,
            input_tokens=total_input_tokens,
            output_tokens=total_output_tokens,
            estimated_cost_usd=estimated_cost,
            outcome_status=outcome_status,
            approval_id=approval_id,
        )

        with session_scope(self._session_factory) as session:
            emit_request_telemetry(session, telemetry, logger=self._logger)
            service.record_audit_event(
                session,
                trace_id=active_trace_id,
                event_type="REQUEST_COMPLETED",
                actor="clinical-ops-agent",
                entity_type="request",
                entity_id=active_trace_id,
                outcome_status=outcome_status.value,
                details={
                    "final_state": state.value,
                    "steps_taken": steps_taken,
                    "tool_calls_count": tool_calls_count,
                    "estimated_cost_usd": estimated_cost,
                    "approval_id": approval_id,
                },
            )

        return AgentRunResult(
            trace_id=active_trace_id,
            final_state=state,
            outcome_status=outcome_status,
            summary=final_summary,
            approval_id=approval_id,
            requires_human_approval=requires_human_approval,
            proposed_change=proposed_change,
            validation_errors=last_validation_errors,
            model_name=model_name,
            steps_taken=steps_taken,
            tool_calls_count=tool_calls_count,
            input_tokens=total_input_tokens,
            output_tokens=total_output_tokens,
            estimated_cost_usd=estimated_cost,
            latency_ms=latency_ms,
            state_transitions=transitions,
            steps=steps,
        )
