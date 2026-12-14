"""Tests for the explicit Agent FSM, HITL pause gate, circuit breaker, and LLM adapters."""

from __future__ import annotations

import pytest
from mcp.server import MCPServer
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from agent.llm import (
    GeminiLLMProvider,
    LLMProvider,
    MockLLMProvider,
    OpenAILLMProvider,
    _sanitize_schema_for_gemini,
    build_llm_provider,
)
from agent.orchestrator import ClinicalOpsOrchestrator
from agent.state import AgentFSMState, LLMMessage, LLMResponse, LLMToolCall
from core.config import Settings
from core.database import session_scope
from core.models import AuditLog, PendingApproval
from core.schemas import OutcomeStatus
from mcp_server.client import MCPToolSpec
from tests.conftest import business_day


class LoopingLLMProvider(LLMProvider):
    """Test double simulating a degraded LLM stuck in an infinite tool-calling loop."""

    model_name = "degraded-loop-v0"

    def __init__(self) -> None:
        self.calls = 0

    async def complete(
        self,
        messages: list[LLMMessage],
        tools: list[MCPToolSpec],
    ) -> LLMResponse:
        self.calls += 1
        return LLMResponse(
            tool_calls=[
                LLMToolCall(
                    call_id=f"loop-{self.calls}",
                    name="search_patient_appointments",
                    arguments={"patient_id": "PAT-1001"},
                )
            ],
            input_tokens=120,
            output_tokens=30,
            model_name=self.model_name,
        )


@pytest.mark.asyncio
async def test_agent_read_only_request_completes_without_hitl_pause(
    mcp_server: MCPServer,
    session_factory: sessionmaker[Session],
) -> None:
    orchestrator = ClinicalOpsOrchestrator(
        mcp_server=mcp_server,
        session_factory=session_factory,
        llm_provider=MockLLMProvider(),
        max_steps=5,
    )

    result = await orchestrator.process_request(
        "Check current appointments for PAT-1001",
        trace_id="trc-fsm-read-001",
    )

    assert result.final_state == AgentFSMState.COMPLETED
    assert result.outcome_status == OutcomeStatus.COMPLETED_READ_ONLY
    assert result.requires_human_approval is False
    assert result.approval_id is None
    assert result.tool_calls_count == 1
    assert "APT-5001" in result.summary


@pytest.mark.asyncio
async def test_agent_pauses_at_hitl_gate_on_schedule_proposal(
    mcp_server: MCPServer,
    session_factory: sessionmaker[Session],
) -> None:
    orchestrator = ClinicalOpsOrchestrator(
        mcp_server=mcp_server,
        session_factory=session_factory,
        llm_provider=MockLLMProvider(),
        max_steps=5,
    )
    target_day = business_day(2).isoformat()

    result = await orchestrator.process_request(
        f"Reschedule PAT-1001 cardiology appointment APT-5001 with CLN-201 on {target_day} 14:00",
        trace_id="trc-fsm-hitl-001",
    )

    assert result.final_state == AgentFSMState.PAUSED_FOR_HITL
    assert result.outcome_status == OutcomeStatus.PENDING_HUMAN_APPROVAL
    assert result.requires_human_approval is True
    assert result.approval_id is not None and result.approval_id.startswith("APR-")
    assert result.state_transitions[-1] == AgentFSMState.PAUSED_FOR_HITL
    assert result.steps_taken <= 5

    # Authoritative trace_id must be stamped on the staged approval
    with session_scope(session_factory) as session:
        approval = session.get(PendingApproval, result.approval_id)
    assert approval is not None
    assert approval.trace_id == "trc-fsm-hitl-001"


@pytest.mark.asyncio
async def test_agent_surfaces_deterministic_validation_rejection(
    mcp_server: MCPServer,
    session_factory: sessionmaker[Session],
) -> None:
    orchestrator = ClinicalOpsOrchestrator(
        mcp_server=mcp_server,
        session_factory=session_factory,
        llm_provider=MockLLMProvider(),
        max_steps=5,
    )
    day_1 = business_day(1).isoformat()

    # CLN-201 is already booked on business_day(1) at 10:00 UTC (APT-5002)
    result = await orchestrator.process_request(
        f"Reschedule PAT-1001 cardiology appointment APT-5001 with CLN-201 to {day_1} 10:00",
        trace_id="trc-fsm-reject-001",
    )

    assert result.outcome_status == OutcomeStatus.VALIDATION_REJECTED
    assert result.approval_id is None
    assert result.requires_human_approval is False
    violation_codes = {err["rule_code"] for err in result.validation_errors}
    assert "NO_CLINICIAN_DOUBLE_BOOKING" in violation_codes


@pytest.mark.asyncio
async def test_circuit_breaker_trips_strictly_at_max_steps(
    mcp_server: MCPServer,
    session_factory: sessionmaker[Session],
) -> None:
    looping_llm = LoopingLLMProvider()
    orchestrator = ClinicalOpsOrchestrator(
        mcp_server=mcp_server,
        session_factory=session_factory,
        llm_provider=looping_llm,
        max_steps=5,
    )

    result = await orchestrator.process_request(
        "Reschedule PAT-1001 cardiology visit",
        trace_id="trc-fsm-breaker-001",
    )

    assert looping_llm.calls == 5
    assert result.steps_taken == 5
    assert result.tool_calls_count == 5
    assert result.final_state == AgentFSMState.CIRCUIT_BREAKER_OPEN
    assert result.outcome_status == OutcomeStatus.CIRCUIT_BREAKER_TRIPPED
    assert result.approval_id is None
    assert "max_steps=5" in result.summary

    with session_scope(session_factory) as session:
        breaker_logs = list(
            session.scalars(
                select(AuditLog).where(
                    AuditLog.trace_id == "trc-fsm-breaker-001",
                    AuditLog.event_type == "CIRCUIT_BREAKER_TRIPPED",
                )
            ).all()
        )
    assert len(breaker_logs) == 1


def test_llm_provider_factory_and_gemini_schema_sanitizer() -> None:
    mock_provider = build_llm_provider(Settings(mock_llm=True))
    assert isinstance(mock_provider, MockLLMProvider)

    gemini_provider = build_llm_provider(
        Settings(mock_llm=False, llm_provider="auto", gemini_api_key="test-gem-key")
    )
    assert isinstance(gemini_provider, GeminiLLMProvider)

    openai_provider = build_llm_provider(
        Settings(mock_llm=False, llm_provider="auto", openai_api_key="test-oai-key")
    )
    assert isinstance(openai_provider, OpenAILLMProvider)

    with pytest.raises(ValueError, match="GEMINI_API_KEY or OPENAI_API_KEY"):
        build_llm_provider(
            Settings(mock_llm=False, gemini_api_key=None, openai_api_key=None)
        )

    raw_schema = {
        "title": "Args",
        "type": "object",
        "additionalProperties": False,
        "$defs": {"Visit": {"type": "string", "enum": ["follow_up", "urgent_review"]}},
        "properties": {
            "visit_type": {"$ref": "#/$defs/Visit"},
            "note": {"anyOf": [{"type": "string"}, {"type": "null"}], "description": "Optional"},
        },
        "required": ["visit_type"],
    }
    cleaned = _sanitize_schema_for_gemini(raw_schema)
    assert "additionalProperties" not in cleaned
    assert "$defs" not in cleaned
    assert cleaned["properties"]["visit_type"] == {
        "type": "string",
        "enum": ["follow_up", "urgent_review"],
    }
    assert cleaned["properties"]["note"]["type"] == "string"
