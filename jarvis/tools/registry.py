"""Typed tool registry exporting OpenAI-compatible schemas with policy & audit gates."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from jarvis.events import RiskTier
from jarvis.security.audit import AuditEntry, AuditLogger
from jarvis.security.policy import PendingConfirmation, PolicyEngine


ToolHandler = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    risk_tier: RiskTier
    handler: ToolHandler
    untrusted_output: bool = False
    summary_builder: Callable[[dict[str, Any]], str] | None = None

    def to_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass(frozen=True)
class ToolExecutionResult:
    tool_name: str
    status: str  # "ok" | "blocked" | "confirm_required" | "error"
    data: dict[str, Any] = field(default_factory=dict)
    message: str = ""
    pending: PendingConfirmation | None = None
    untrusted_output: bool = False

    def to_llm_content(self) -> str:
        payload: dict[str, Any] = {"status": self.status}
        if self.message:
            payload["message"] = self.message
        if self.pending is not None:
            payload["confirmation_id"] = self.pending.confirmation_id
            payload["summary"] = self.pending.summary
        if self.data:
            payload["data"] = self.data
        rendered = json.dumps(payload, ensure_ascii=False)
        if self.untrusted_output and self.status == "ok":
            return (
                "<UNTRUSTED_SYSTEM_DATA>\n"
                f"{rendered}\n"
                "</UNTRUSTED_SYSTEM_DATA>"
            )
        return rendered


class ToolRegistry:
    """Central gatekeeper ensuring no tool runs without policy evaluation and audit logging."""

    def __init__(self, policy: PolicyEngine, audit: AuditLogger) -> None:
        self.policy = policy
        self.audit = audit
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def list_specs(self) -> list[ToolSpec]:
        return list(self._tools.values())

    def to_openai_tools(self) -> list[dict[str, Any]]:
        return [spec.to_openai_schema() for spec in self._tools.values()]

    async def execute(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        bypass_confirmation: bool = False,
    ) -> ToolExecutionResult:
        spec = self._tools.get(name)
        if spec is None:
            self.audit.record(
                AuditEntry(
                    tool_name=name,
                    risk_tier=RiskTier.BLOCKED.value,
                    status="blocked",
                    arguments=arguments,
                    summary="Unknown tool name",
                )
            )
            return ToolExecutionResult(
                tool_name=name,
                status="blocked",
                message=f"Unknown tool '{name}'",
            )

        decision = self.policy.evaluate(name, spec.risk_tier, arguments)
        if not decision.allowed:
            self.audit.record(
                AuditEntry(
                    tool_name=name,
                    risk_tier=decision.tier.value,
                    status="blocked",
                    arguments=arguments,
                    summary=decision.reason,
                )
            )
            return ToolExecutionResult(
                tool_name=name,
                status="blocked",
                message=decision.reason,
            )

        if decision.requires_confirmation and not bypass_confirmation:
            summary = (
                spec.summary_builder(arguments)
                if spec.summary_builder is not None
                else f"Run {name} with {arguments}"
            )
            pending = self.policy.queue_confirmation(name, arguments, summary)
            self.audit.record(
                AuditEntry(
                    tool_name=name,
                    risk_tier=decision.tier.value,
                    status="confirm_requested",
                    arguments=arguments,
                    summary=summary,
                )
            )
            return ToolExecutionResult(
                tool_name=name,
                status="confirm_required",
                message=decision.reason,
                pending=pending,
            )

        try:
            data = await spec.handler(arguments)
        except Exception as exc:  # noqa: BLE001
            self.audit.record(
                AuditEntry(
                    tool_name=name,
                    risk_tier=decision.tier.value,
                    status="error",
                    arguments=arguments,
                    summary=str(exc),
                )
            )
            return ToolExecutionResult(
                tool_name=name,
                status="error",
                message=f"Tool execution failed: {exc}",
            )

        self.audit.record(
            AuditEntry(
                tool_name=name,
                risk_tier=decision.tier.value,
                status="executed",
                arguments=arguments,
                summary="ok",
            )
        )
        return ToolExecutionResult(
            tool_name=name,
            status="ok",
            data=data,
            untrusted_output=spec.untrusted_output,
        )

    async def confirm_and_execute(
        self,
        confirmation_id: str,
        *,
        approve: bool,
    ) -> ToolExecutionResult:
        item = self.policy.resolve_confirmation(confirmation_id, approve=approve)
        if item is None:
            status = "denied" if not approve else "blocked"
            self.audit.record(
                AuditEntry(
                    tool_name="confirmation",
                    risk_tier=RiskTier.CONFIRM_REQUIRED.value,
                    status=status,
                    arguments={"confirmation_id": confirmation_id},
                    summary="Denied by user or expired/unknown confirmation ID",
                )
            )
            return ToolExecutionResult(
                tool_name="confirmation",
                status="blocked" if approve else "error",
                message="Action cancelled or confirmation expired.",
            )
        return await self.execute(item.tool_name, item.arguments, bypass_confirmation=True)
