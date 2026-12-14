"""LLM provider adapters: deterministic MockLLMProvider, Gemini API, and OpenAI API.

All providers share a single typed interface (`LLMProvider`) accepting MCP tool
schemas directly and returning normalized `LLMResponse` payloads with token usage.
"""

from __future__ import annotations

import json
import re
import uuid
from abc import ABC, abstractmethod
from datetime import UTC, date, datetime, time, timedelta
from typing import Any

import httpx

from agent.state import LLMMessage, LLMResponse, LLMToolCall
from core.config import Settings
from core.seed import next_business_day
from mcp_server.client import MCPToolSpec

KNOWN_SPECIALTIES: tuple[str, ...] = (
    "cardiology",
    "neurology",
    "oncology",
    "orthopedics",
    "primary_care",
)

PATIENT_ID_RE = re.compile(r"\bPAT-\d+\b", re.IGNORECASE)
CLINICIAN_ID_RE = re.compile(r"\bCLN-\d+\b", re.IGNORECASE)
APPOINTMENT_ID_RE = re.compile(r"\bAPT-[A-Z0-9]+\b", re.IGNORECASE)
DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
TIME_RE = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)\b")
DURATION_RE = re.compile(r"\b(15|30|45|60)\s*(?:min|mins|minute|minutes|m)\b", re.IGNORECASE)


def _approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _sanitize_schema_for_gemini(schema: dict[str, Any]) -> dict[str, Any]:
    """Strip JSON Schema keywords unsupported by Gemini functionDeclarations."""
    defs = schema.get("$defs", {}) if isinstance(schema.get("$defs"), dict) else {}

    def _clean(node: Any) -> Any:
        if isinstance(node, list):
            return [_clean(item) for item in node]
        if not isinstance(node, dict):
            return node

        if "$ref" in node and isinstance(node["$ref"], str):
            ref_name = node["$ref"].split("/")[-1]
            if ref_name in defs:
                return _clean(defs[ref_name])
            return {"type": "string"}

        if "anyOf" in node and isinstance(node["anyOf"], list):
            non_null = [
                opt for opt in node["anyOf"] if isinstance(opt, dict) and opt.get("type") != "null"
            ]
            if non_null:
                merged = dict(non_null[0])
                if "description" in node and "description" not in merged:
                    merged["description"] = node["description"]
                return _clean(merged)

        cleaned: dict[str, Any] = {}
        allowed_keys = {
            "type",
            "description",
            "properties",
            "required",
            "enum",
            "items",
        }
        for key, value in node.items():
            if key not in allowed_keys:
                continue
            if key == "properties" and isinstance(value, dict):
                cleaned[key] = {k: _clean(v) for k, v in value.items()}
            elif key == "items":
                cleaned[key] = _clean(value)
            else:
                cleaned[key] = value
        return cleaned

    result = _clean(schema)
    return result if isinstance(result, dict) else {"type": "object", "properties": {}}


class LLMProvider(ABC):
    """Abstract interface implemented by offline mock and live LLM providers."""

    model_name: str

    @abstractmethod
    async def complete(
        self,
        messages: list[LLMMessage],
        tools: list[MCPToolSpec],
    ) -> LLMResponse:
        """Generate the next assistant turn (either tool call(s) or final text)."""


class MockLLMProvider(LLMProvider):
    """Deterministic offline clinical-ops planner for local execution and CI tests.

    Executes the exact same multi-step MCP tool-calling workflow as a live LLM:
    1. Reads patient context (`search_patient_appointments`).
    2. For schedule/reschedule/referral requests, queries protocol constraints and
       clinician availability (`get_protocol_constraints`, `check_clinician_availability`).
    3. Stages a change via `propose_schedule_change` (triggering HITL pause).
    4. Surfaces deterministic validation violations if a proposal is rejected.
    """

    def __init__(self, *, model_name: str = "mock-llm-v1") -> None:
        self.model_name = model_name

    def _extract_user_request(self, messages: list[LLMMessage]) -> str:
        for msg in messages:
            if msg.role == "user":
                return msg.content
        return ""

    def _tool_outputs_by_name(self, messages: list[LLMMessage]) -> dict[str, list[dict[str, Any]]]:
        outputs: dict[str, list[dict[str, Any]]] = {}
        for msg in messages:
            if msg.role == "tool" and msg.tool_name:
                try:
                    parsed = json.loads(msg.content)
                    payload = parsed if isinstance(parsed, dict) else {"raw": parsed}
                except json.JSONDecodeError:
                    payload = {"raw": msg.content}
                outputs.setdefault(msg.tool_name, []).append(payload)
        return outputs

    def _detect_intent(self, text: str) -> str:
        lower = text.lower()
        if any(word in lower for word in ("cancel", "cancellation")):
            return "cancel"
        if any(word in lower for word in ("reschedule", "move ", "shift ", "change appointment")):
            return "reschedule"
        if any(word in lower for word in ("referral", "refer ")):
            return "referral_booking"
        if any(word in lower for word in ("schedule", "book ", "new appointment", "slot")):
            return "schedule"
        return "read_only"

    def _extract_specialty(
        self,
        text: str,
        patient_payload: dict[str, Any] | None = None,
    ) -> str:
        lower = text.lower().replace("primary care", "primary_care")
        for spec in KNOWN_SPECIALTIES:
            if spec in lower:
                return spec
        if patient_payload and isinstance(patient_payload.get("primary_specialty"), str):
            return str(patient_payload["primary_specialty"]).lower()
        return "cardiology"

    def _extract_target_date(
        self,
        text: str,
        patient_payload: dict[str, Any] | None = None,
    ) -> date:
        date_match = DATE_RE.search(text)
        if date_match:
            return date.fromisoformat(date_match.group(1))
        if patient_payload:
            appts = patient_payload.get("appointments")
            if isinstance(appts, list) and appts and isinstance(appts[0], dict):
                start_str = appts[0].get("start_time")
                if isinstance(start_str, str):
                    existing_date = datetime.fromisoformat(start_str).date()
                    return next_business_day(existing_date, 1)
        return next_business_day(datetime.now(UTC).date(), 2)

    async def complete(
        self,
        messages: list[LLMMessage],
        tools: list[MCPToolSpec],
    ) -> LLMResponse:
        prompt_blob = json.dumps(
            [m.model_dump() for m in messages] + [t.model_dump() for t in tools],
            default=str,
        )
        input_tokens = _approx_tokens(prompt_blob)

        user_text = self._extract_user_request(messages)
        tool_outputs = self._tool_outputs_by_name(messages)
        intent = self._detect_intent(user_text)

        patient_match = PATIENT_ID_RE.search(user_text)
        patient_id = patient_match.group(0).upper() if patient_match else "PAT-1001"

        clinician_match = CLINICIAN_ID_RE.search(user_text)
        requested_clinician_id = clinician_match.group(0).upper() if clinician_match else None

        appt_match = APPOINTMENT_ID_RE.search(user_text)
        requested_appt_id = appt_match.group(0).upper() if appt_match else None

        # Step 1: Always inspect patient record & existing appointments first
        if "search_patient_appointments" not in tool_outputs:
            call = LLMToolCall(
                call_id=f"mock-call-{uuid.uuid4().hex[:8]}",
                name="search_patient_appointments",
                arguments={"patient_id": patient_id, "include_inactive": False},
            )
            return LLMResponse(
                tool_calls=[call],
                input_tokens=input_tokens,
                output_tokens=_approx_tokens(call.model_dump_json()),
                model_name=self.model_name,
            )

        patient_data = tool_outputs["search_patient_appointments"][-1]

        # Handle unknown patient gracefully
        if not patient_data.get("patient_exists", False):
            reply = (
                f"Patient '{patient_id}' was not found in the clinical System of Record. "
                "Please verify the de-identified patient identifier before retrying."
            )
            return LLMResponse(
                content=reply,
                input_tokens=input_tokens,
                output_tokens=_approx_tokens(reply),
                model_name=self.model_name,
            )

        # Read-only lookup request finishes immediately after inspecting patient schedule
        if intent == "read_only":
            appointments = patient_data.get("appointments", [])
            alias = patient_data.get("patient_alias", patient_id)
            if not appointments:
                reply = f"{alias} ({patient_id}) currently has no active scheduled appointments."
            else:
                lines = [
                    f"- {a['appointment_id']}: {a['specialty']} ({a['visit_type']}) with "
                    f"{a['clinician_name']} ({a['clinician_id']}) at {a['start_time']} "
                    f"[{a['status']}]"
                    for a in appointments
                ]
                reply = (
                    f"Active schedule for {alias} ({patient_id}):\n" + "\n".join(lines)
                )
            return LLMResponse(
                content=reply,
                input_tokens=input_tokens,
                output_tokens=_approx_tokens(reply),
                model_name=self.model_name,
            )

        # If a schedule change was already proposed and rejected, report violations clearly
        if "propose_schedule_change" in tool_outputs:
            last_proposal = tool_outputs["propose_schedule_change"][-1]
            message = str(last_proposal.get("message", "Proposal rejected by deterministic rules."))
            reply = (
                f"Unable to stage schedule change due to deterministic clinical validation "
                f"rules: {message}"
            )
            return LLMResponse(
                content=reply,
                input_tokens=input_tokens,
                output_tokens=_approx_tokens(reply),
                model_name=self.model_name,
            )

        specialty = self._extract_specialty(user_text, patient_data)
        target_date = self._extract_target_date(user_text, patient_data)
        duration_match = DURATION_RE.search(user_text)
        default_duration = 45 if specialty in ("neurology", "oncology") else 30
        duration_minutes = int(duration_match.group(1)) if duration_match else default_duration

        # Step 2: Check clinical protocol constraints & clinician availability in parallel
        if (
            "get_protocol_constraints" not in tool_outputs
            and "check_clinician_availability" not in tool_outputs
        ):
            visit_type = (
                "referral_consult"
                if intent == "referral_booking"
                else ("urgent_review" if "urgent" in user_text.lower() else "follow_up")
            )
            calls = [
                LLMToolCall(
                    call_id=f"mock-call-{uuid.uuid4().hex[:8]}",
                    name="get_protocol_constraints",
                    arguments={"specialty": specialty, "visit_type": visit_type},
                ),
                LLMToolCall(
                    call_id=f"mock-call-{uuid.uuid4().hex[:8]}",
                    name="check_clinician_availability",
                    arguments={
                        "specialty": specialty,
                        "target_date": target_date.isoformat(),
                        "clinician_id": requested_clinician_id,
                        "duration_minutes": duration_minutes,
                    },
                ),
            ]
            return LLMResponse(
                tool_calls=calls,
                input_tokens=input_tokens,
                output_tokens=_approx_tokens(json.dumps([c.model_dump() for c in calls])),
                model_name=self.model_name,
            )

        # Step 3: Stage proposal via `propose_schedule_change` (HITL write gate)
        availability_data = (
            tool_outputs["check_clinician_availability"][-1]
            if "check_clinician_availability" in tool_outputs
            else {}
        )
        available_slots = availability_data.get("available_slots", [])

        existing_appointments = patient_data.get("appointments", [])
        target_appt_id = requested_appt_id
        if intent in ("reschedule", "cancel") and not target_appt_id and existing_appointments:
            target_appt_id = str(existing_appointments[0]["appointment_id"])

        visit_type = (
            "referral_consult"
            if intent == "referral_booking"
            else ("urgent_review" if "urgent" in user_text.lower() else "follow_up")
        )

        time_match = TIME_RE.search(user_text)
        if intent == "cancel" and existing_appointments:
            matched_appt = next(
                (a for a in existing_appointments if a["appointment_id"] == target_appt_id),
                existing_appointments[0],
            )
            clinician_id = requested_clinician_id or str(matched_appt["clinician_id"])
            start_iso = str(matched_appt["start_time"])
            end_iso = str(matched_appt["end_time"])
            specialty = str(matched_appt["specialty"])
        elif time_match:
            hour = int(time_match.group(1))
            minute = int(time_match.group(2))
            start_dt = datetime.combine(target_date, time(hour, minute), tzinfo=UTC)
            end_dt = start_dt + timedelta(minutes=duration_minutes)
            start_iso = start_dt.isoformat()
            end_iso = end_dt.isoformat()
            if requested_clinician_id:
                clinician_id = requested_clinician_id
            elif available_slots:
                clinician_id = str(available_slots[0]["clinician_id"])
            elif existing_appointments:
                clinician_id = str(existing_appointments[0]["clinician_id"])
            else:
                clinician_id = "CLN-201"
        elif available_slots:
            chosen = available_slots[0]
            clinician_id = requested_clinician_id or str(chosen["clinician_id"])
            start_iso = str(chosen["start_time"])
            end_iso = str(chosen["end_time"])
        else:
            # No slots found (e.g., weekend or clinician specialty mismatch) -> attempt
            # deterministic proposal with requested parameters so validator records rule failure
            clinician_id = requested_clinician_id or "CLN-201"
            start_dt = datetime.combine(target_date, time(10, 0), tzinfo=UTC)
            end_dt = start_dt + timedelta(minutes=duration_minutes)
            start_iso = start_dt.isoformat()
            end_iso = end_dt.isoformat()

        propose_args: dict[str, Any] = {
            "action_type": intent,
            "patient_id": patient_id,
            "clinician_id": clinician_id,
            "specialty": specialty,
            "visit_type": visit_type,
            "proposed_start_time": start_iso,
            "proposed_end_time": end_iso,
            "target_appointment_id": target_appt_id,
            "rationale": f"Automated clinical ops proposal derived from request: {user_text[:200]}",
        }
        propose_call = LLMToolCall(
            call_id=f"mock-call-{uuid.uuid4().hex[:8]}",
            name="propose_schedule_change",
            arguments=propose_args,
        )
        return LLMResponse(
            tool_calls=[propose_call],
            input_tokens=input_tokens,
            output_tokens=_approx_tokens(propose_call.model_dump_json()),
            model_name=self.model_name,
        )


class OpenAILLMProvider(LLMProvider):
    """Typed OpenAI Chat Completions API adapter using httpx."""

    def __init__(
        self,
        *,
        api_key: str,
        model_name: str = "gpt-4o-mini",
        timeout_seconds: float = 30.0,
        base_url: str = "https://api.openai.com/v1",
    ) -> None:
        self._api_key = api_key
        self.model_name = model_name
        self._timeout = timeout_seconds
        self._base_url = base_url.rstrip("/")

    async def complete(
        self,
        messages: list[LLMMessage],
        tools: list[MCPToolSpec],
    ) -> LLMResponse:
        serialized_messages: list[dict[str, Any]] = []
        for msg in messages:
            if msg.role == "assistant" and msg.tool_calls:
                serialized_messages.append(
                    {
                        "role": "assistant",
                        "content": msg.content or None,
                        "tool_calls": [
                            {
                                "id": tc.call_id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": json.dumps(tc.arguments),
                                },
                            }
                            for tc in msg.tool_calls
                        ],
                    }
                )
            elif msg.role == "tool":
                serialized_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": msg.tool_call_id or "unknown",
                        "content": msg.content,
                    }
                )
            else:
                serialized_messages.append({"role": msg.role, "content": msg.content})

        openai_tools = [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.input_schema,
                },
            }
            for t in tools
        ]

        payload: dict[str, Any] = {
            "model": self.model_name,
            "temperature": 0.0,
            "messages": serialized_messages,
            "tools": openai_tools,
            "tool_choice": "auto",
        }

        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.post(
                f"{self._base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()

        choice_msg = data["choices"][0]["message"]
        parsed_calls: list[LLMToolCall] = []
        for raw_call in choice_msg.get("tool_calls") or []:
            raw_args = raw_call["function"].get("arguments", "{}")
            args_dict = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            parsed_calls.append(
                LLMToolCall(
                    call_id=str(raw_call.get("id", uuid.uuid4().hex)),
                    name=str(raw_call["function"]["name"]),
                    arguments=args_dict,
                )
            )

        usage = data.get("usage", {})
        return LLMResponse(
            content=choice_msg.get("content"),
            tool_calls=parsed_calls,
            input_tokens=int(usage.get("prompt_tokens", 0)),
            output_tokens=int(usage.get("completion_tokens", 0)),
            model_name=self.model_name,
        )


class GeminiLLMProvider(LLMProvider):
    """Typed Google Gemini generateContent API adapter using httpx."""

    def __init__(
        self,
        *,
        api_key: str,
        model_name: str = "gemini-2.5-flash",
        timeout_seconds: float = 30.0,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
    ) -> None:
        self._api_key = api_key
        self.model_name = model_name
        self._timeout = timeout_seconds
        self._base_url = base_url.rstrip("/")

    async def complete(
        self,
        messages: list[LLMMessage],
        tools: list[MCPToolSpec],
    ) -> LLMResponse:
        system_parts: list[dict[str, str]] = []
        contents: list[dict[str, Any]] = []

        for msg in messages:
            if msg.role == "system":
                system_parts.append({"text": msg.content})
            elif msg.role == "user":
                contents.append({"role": "user", "parts": [{"text": msg.content}]})
            elif msg.role == "assistant":
                parts: list[dict[str, Any]] = []
                if msg.content:
                    parts.append({"text": msg.content})
                for tc in msg.tool_calls:
                    parts.append(
                        {"functionCall": {"name": tc.name, "args": tc.arguments}}
                    )
                if parts:
                    contents.append({"role": "model", "parts": parts})
            elif msg.role == "tool":
                try:
                    response_obj = json.loads(msg.content)
                    if not isinstance(response_obj, dict):
                        response_obj = {"result": response_obj}
                except json.JSONDecodeError:
                    response_obj = {"result": msg.content}
                contents.append(
                    {
                        "role": "user",
                        "parts": [
                            {
                                "functionResponse": {
                                    "name": msg.tool_name or "tool",
                                    "response": response_obj,
                                }
                            }
                        ],
                    }
                )

        function_declarations = [
            {
                "name": t.name,
                "description": t.description,
                "parameters": _sanitize_schema_for_gemini(t.input_schema),
            }
            for t in tools
        ]

        payload: dict[str, Any] = {
            "contents": contents,
            "tools": [{"functionDeclarations": function_declarations}],
            "generationConfig": {"temperature": 0.0},
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": system_parts}

        url = f"{self._base_url}/models/{self.model_name}:generateContent"
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.post(
                url,
                params={"key": self._api_key},
                headers={"Content-Type": "application/json"},
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()

        candidates = data.get("candidates") or []
        parts_out = (
            candidates[0].get("content", {}).get("parts", []) if candidates else []
        )

        text_chunks: list[str] = []
        parsed_calls: list[LLMToolCall] = []
        for part in parts_out:
            if isinstance(part, dict) and "text" in part:
                text_chunks.append(str(part["text"]))
            elif isinstance(part, dict) and "functionCall" in part:
                fn = part["functionCall"]
                parsed_calls.append(
                    LLMToolCall(
                        call_id=f"gem-call-{uuid.uuid4().hex[:8]}",
                        name=str(fn["name"]),
                        arguments=dict(fn.get("args") or {}),
                    )
                )

        usage = data.get("usageMetadata", {})
        return LLMResponse(
            content="\n".join(text_chunks) if text_chunks else None,
            tool_calls=parsed_calls,
            input_tokens=int(usage.get("promptTokenCount", 0)),
            output_tokens=int(usage.get("candidatesTokenCount", 0)),
            model_name=self.model_name,
        )


def build_llm_provider(settings: Settings) -> LLMProvider:
    """Instantiate the configured LLM provider (Mock, Gemini, or OpenAI)."""
    if settings.mock_llm:
        return MockLLMProvider()

    if settings.llm_provider == "gemini" or (
        settings.llm_provider == "auto" and settings.gemini_api_key
    ):
        if not settings.gemini_api_key:
            raise ValueError(
                "LLM_PROVIDER=gemini requires GEMINI_API_KEY when MOCK_LLM=false."
            )
        return GeminiLLMProvider(
            api_key=settings.gemini_api_key,
            model_name=settings.gemini_model,
            timeout_seconds=settings.llm_timeout_seconds,
        )

    if settings.llm_provider == "openai" or (
        settings.llm_provider == "auto" and settings.openai_api_key
    ):
        if not settings.openai_api_key:
            raise ValueError(
                "LLM_PROVIDER=openai requires OPENAI_API_KEY when MOCK_LLM=false."
            )
        return OpenAILLMProvider(
            api_key=settings.openai_api_key,
            model_name=settings.openai_model,
            timeout_seconds=settings.llm_timeout_seconds,
        )

    raise ValueError(
        "MOCK_LLM=false requires either GEMINI_API_KEY or OPENAI_API_KEY to be set."
    )
