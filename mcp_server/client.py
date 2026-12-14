"""Typed MCP Client gateway bridging the Agent Orchestrator to the MCP Server.

Uses the official `mcp.Client` over genuine MCP JSON-RPC 2.0 session streams so
every tool discovery (`list_tools`) and invocation (`call_tool`) exercises the
real Model Context Protocol contract.
"""

from __future__ import annotations

import json
import time
from types import TracebackType
from typing import Any

from mcp import Client, types
from mcp.server import MCPServer
from pydantic import BaseModel, Field


class MCPToolSpec(BaseModel):
    """Normalized tool metadata discovered from the MCP server."""

    name: str
    description: str
    input_schema: dict[str, Any]
    read_only_hint: bool = False


class MCPToolInvocationResult(BaseModel):
    """Structured result of invoking a tool over MCP."""

    tool_name: str
    arguments: dict[str, Any]
    is_error: bool
    payload: dict[str, Any] = Field(default_factory=dict)
    raw_text: str = ""
    latency_ms: float = 0.0


class MCPToolGateway:
    """Async context manager maintaining a live MCP Client session to an MCPServer."""

    def __init__(self, server: MCPServer) -> None:
        self._server = server
        self._client: Client | None = None

    async def __aenter__(self) -> MCPToolGateway:
        self._client = Client(self._server)
        await self._client.__aenter__()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        if self._client is not None:
            await self._client.__aexit__(exc_type, exc_val, exc_tb)
            self._client = None

    def _require_client(self) -> Client:
        if self._client is None:
            raise RuntimeError("MCPToolGateway must be entered using 'async with'.")
        return self._client

    async def list_tool_specs(self) -> list[MCPToolSpec]:
        """Query the MCP server for its typed tool catalog."""
        client = self._require_client()
        result = await client.list_tools()
        specs: list[MCPToolSpec] = []
        for tool in result.tools:
            read_only = bool(
                tool.annotations and tool.annotations.read_only_hint is True
            )
            specs.append(
                MCPToolSpec(
                    name=tool.name,
                    description=tool.description or "",
                    input_schema=dict(tool.input_schema),
                    read_only_hint=read_only,
                )
            )
        return specs

    async def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> MCPToolInvocationResult:
        """Invoke a registered MCP tool over JSON-RPC and normalize its response."""
        client = self._require_client()
        started = time.perf_counter()
        call_result = await client.call_tool(tool_name, arguments)
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)

        text_parts: list[str] = []
        for block in call_result.content:
            if isinstance(block, types.TextContent):
                text_parts.append(block.text)
        raw_text = "\n".join(text_parts)

        payload: dict[str, Any] = {}
        if isinstance(call_result.structured_content, dict):
            payload = dict(call_result.structured_content)
        elif raw_text:
            try:
                parsed = json.loads(raw_text)
                if isinstance(parsed, dict):
                    payload = parsed
            except json.JSONDecodeError:
                payload = {"message": raw_text}

        return MCPToolInvocationResult(
            tool_name=tool_name,
            arguments=arguments,
            is_error=bool(call_result.is_error),
            payload=payload,
            raw_text=raw_text,
            latency_ms=elapsed_ms,
        )
