"""Explicit state machine models and message types for the Clinical Ops Agent."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field

from core.schemas import OutcomeStatus


class AgentFSMState(StrEnum):
    """Explicit finite state machine states for deterministic orchestration control."""

    INIT = "INIT"
    THINKING = "THINKING"
    EXECUTING_TOOL = "EXECUTING_TOOL"
    PAUSED_FOR_HITL = "PAUSED_FOR_HITL"
    COMPLETED = "COMPLETED"
    CIRCUIT_BREAKER_OPEN = "CIRCUIT_BREAKER_OPEN"
    FAILED = "FAILED"


class LLMToolCall(BaseModel):
    """Normalized tool invocation emitted by an LLM provider."""

    call_id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class LLMMessage(BaseModel):
    """Provider-agnostic conversation turn message."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    tool_calls: list[LLMToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    tool_name: str | None = None


class LLMResponse(BaseModel):
    """Normalized completion payload with token accounting."""

    content: str | None = None
    tool_calls: list[LLMToolCall] = Field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    model_name: str


class AgentStepRecord(BaseModel):
    """Trace entry for a single FSM reasoning or MCP tool execution step."""

    step_number: int
    state: AgentFSMState
    tool_name: str | None = None
    tool_arguments: dict[str, Any] | None = None
    tool_is_error: bool | None = None
    tool_latency_ms: float | None = None
    summary: str


class AgentRunResult(BaseModel):
    """Complete result returned by the agent orchestrator for an operational request."""

    trace_id: str
    final_state: AgentFSMState
    outcome_status: OutcomeStatus
    summary: str
    approval_id: str | None = None
    requires_human_approval: bool = False
    proposed_change: dict[str, Any] | None = None
    validation_errors: list[dict[str, Any]] = Field(default_factory=list)
    model_name: str
    steps_taken: int
    tool_calls_count: int
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    latency_ms: float
    state_transitions: list[AgentFSMState] = Field(default_factory=list)
    steps: list[AgentStepRecord] = Field(default_factory=list)
