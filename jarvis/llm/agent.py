"""Core assistant turn orchestrator linking preprocessor, memory, context, OmniRoute, and tools."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from jarvis.audio.preprocessor import PreprocessResult, TranscriptPreprocessor
from jarvis.config import JarvisConfig
from jarvis.context import SystemContextProvider
from jarvis.events import AssistantState, JarvisEvent
from jarvis.llm.omniroute import OmniRouteClient, OmniRouteError
from jarvis.llm.prompts import SUMMARY_SYSTEM_PROMPT, build_system_messages
from jarvis.memory.store import MemoryStore
from jarvis.security.policy import PendingConfirmation
from jarvis.tools.registry import ToolExecutionResult, ToolRegistry


_COMPLEX_QUERY_RE = re.compile(
    r"\b(?:explain|compare|debug|write|script|code|plan|summarize|analyze|why|how does|help me build)\b",
    re.IGNORECASE,
)

EventSink = Callable[[JarvisEvent], None]


@dataclass
class AgentTurnResult:
    reply: str
    preprocess: PreprocessResult
    model_used: str = ""
    used_fast_path: bool = False
    tool_results: list[ToolExecutionResult] = field(default_factory=list)
    pending_confirmations: list[PendingConfirmation] = field(default_factory=list)
    summarized_count: int = 0
    error: str = ""


class JarvisAgent:
    """Executes voice/text turns through Hinglish preprocessing, memory, context, and OmniRoute."""

    def __init__(
        self,
        cfg: JarvisConfig,
        llm: OmniRouteClient,
        registry: ToolRegistry,
        *,
        memory: MemoryStore | None = None,
        conversation_id: str = "default",
        context_provider: SystemContextProvider | None = None,
        preprocessor: TranscriptPreprocessor | None = None,
        on_event: EventSink | None = None,
    ) -> None:
        self.cfg = cfg
        self.llm = llm
        self.registry = registry
        self.memory = memory
        self.conversation_id = conversation_id
        self.context_provider = context_provider
        self.preprocessor = preprocessor or TranscriptPreprocessor(
            enable_fast_path=cfg.audio.enable_fast_path,
            known_apps=set(cfg.apps.keys()) | set(cfg.apps.values()),
        )
        self.on_event = on_event
        self.history: list[dict[str, Any]] = []
        if self.memory is not None:
            self.memory.ensure_conversation(self.conversation_id)

    def _emit(self, event_type: str, state: AssistantState, **payload: Any) -> None:
        if self.on_event is not None:
            self.on_event(JarvisEvent(type=event_type, state=state, payload=payload))

    def _select_model(self, cleaned_text: str, *, force_fast: bool = False) -> str:
        if force_fast:
            return self.cfg.omniroute.fast_model
        if _COMPLEX_QUERY_RE.search(cleaned_text) or len(cleaned_text) > 120:
            return self.cfg.omniroute.model
        return self.cfg.omniroute.fast_model

    def switch_conversation(self, conversation_id: str, title: str = "Session") -> None:
        self.conversation_id = conversation_id
        self.history.clear()
        if self.memory is not None:
            self.memory.ensure_conversation(conversation_id, title=title)

    def _load_context_history(self) -> tuple[str, list[dict[str, Any]]]:
        if self.memory is None:
            return "", list(self.history[-self.cfg.memory.history_window :])
        conv = self.memory.ensure_conversation(self.conversation_id)
        msgs = self.memory.get_recent_messages(
            self.conversation_id,
            limit=self.cfg.memory.history_window,
        )
        return conv.summary, [{"role": m.role, "content": m.content} for m in msgs]

    def _persist_turn(self, user_text: str, assistant_text: str, *, model: str = "") -> None:
        if self.memory is not None:
            self.memory.append_message(self.conversation_id, "user", user_text)
            self.memory.append_message(self.conversation_id, "assistant", assistant_text, model=model)
        else:
            self._append_in_memory("user", user_text)
            self._append_in_memory("assistant", assistant_text)

    async def maybe_summarize_history(self) -> int:
        """Compress overflowing unsummarized messages into conversations.summary via OmniRoute."""
        if self.memory is None:
            return 0
        overflow = self.memory.get_unsummarized_overflow(
            self.conversation_id,
            trigger_count=self.cfg.memory.summary_trigger_messages,
            keep_recent=self.cfg.memory.summary_keep_recent,
        )
        if not overflow:
            return 0

        conv = self.memory.ensure_conversation(self.conversation_id)
        transcript = "\n".join(f"{m.role.upper()}: {m.content}" for m in overflow)
        prompt = (
            f"Previous summary:\n{conv.summary or '(none)'}\n\n"
            f"New messages to fold into summary:\n{transcript}"
        )
        try:
            resp = await self.llm.chat_completion(
                [
                    {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                model=self.cfg.omniroute.fast_model,
                temperature=0.1,
                no_cache=True,
            )
            if resp.content.strip():
                self.memory.apply_summary(
                    self.conversation_id,
                    resp.content.strip(),
                    [m.id for m in overflow],
                )
                return len(overflow)
        except OmniRouteError:
            # Never fail a user turn if background summarization fails.
            return 0
        return 0

    def _invalidate_snapshot(self) -> None:
        if self.context_provider is not None:
            self.context_provider.invalidate()

    async def handle_text(
        self,
        raw_text: str,
        *,
        force_fast: bool = False,
        disable_fast_path: bool = False,
    ) -> AgentTurnResult:
        prep = self.preprocessor.process(raw_text)
        self._emit(
            "transcript_cleaned",
            AssistantState.THINKING,
            raw=prep.raw,
            cleaned=prep.cleaned,
            steps=prep.applied_steps,
        )

        if prep.is_empty_intent:
            self._emit("idle", AssistantState.IDLE, reason="empty_intent")
            return AgentTurnResult(reply="", preprocess=prep)

        # 1. Direct voice confirmation / cancellation when an action is pending.
        pending_item = self.registry.policy.latest_pending()
        low = prep.cleaned.lower().strip(".!?")
        if pending_item is not None:
            if low in {"confirm", "yes", "haan", "yes confirm", "do it", "proceed", "ok confirm"}:
                exec_res = await self.registry.confirm_and_execute(
                    pending_item.confirmation_id, approve=True
                )
                self._invalidate_snapshot()
                msg = (
                    f"Confirmed and executed {exec_res.tool_name}."
                    if exec_res.status == "ok"
                    else exec_res.message
                )
                self._persist_turn(prep.cleaned, msg, model="confirmation")
                self._emit("reply", AssistantState.IDLE, text=msg, model="confirmation")
                return AgentTurnResult(
                    reply=msg,
                    preprocess=prep,
                    model_used="confirmation",
                    used_fast_path=True,
                    tool_results=[exec_res],
                )
            if low in {"cancel", "no", "nahi", "abort", "stop", "don't"}:
                await self.registry.confirm_and_execute(pending_item.confirmation_id, approve=False)
                self._invalidate_snapshot()
                msg = "Cancelled pending action."
                self._persist_turn(prep.cleaned, msg, model="confirmation")
                self._emit("reply", AssistantState.IDLE, text=msg, model="confirmation")
                return AgentTurnResult(
                    reply=msg,
                    preprocess=prep,
                    model_used="confirmation",
                    used_fast_path=True,
                )

        # 2. Deterministic fast-path for instant single commands (still policy-gated!).
        if not disable_fast_path and prep.fast_path is not None:
            fp = prep.fast_path
            self._emit("tool_start", AssistantState.EXECUTING, tool=fp.tool_name, args=fp.arguments)
            exec_res = await self.registry.execute(fp.tool_name, dict(fp.arguments))
            self._invalidate_snapshot()
            if exec_res.status == "ok":
                reply = self._format_fast_reply(fp.tool_name, exec_res.data)
            elif exec_res.status == "confirm_required" and exec_res.pending is not None:
                reply = f"Confirmation required: {exec_res.pending.summary}. Say confirm or cancel."
                self._emit(
                    "confirm_required",
                    AssistantState.CONFIRM_REQUIRED,
                    confirmation_id=exec_res.pending.confirmation_id,
                    summary=exec_res.pending.summary,
                )
            else:
                reply = f"Blocked: {exec_res.message}"

            self._persist_turn(prep.cleaned, reply, model="fast-path")
            self._emit("reply", AssistantState.IDLE, text=reply, fast_path=True, model="fast-path")
            return AgentTurnResult(
                reply=reply,
                preprocess=prep,
                model_used="fast-path",
                used_fast_path=True,
                tool_results=[exec_res],
                pending_confirmations=[exec_res.pending] if exec_res.pending else [],
            )

        # 3. Full OmniRoute tool-calling loop with persistent memory + live system snapshot.
        chosen_model = self._select_model(prep.cleaned, force_fast=force_fast)
        summary_text, recent_messages = self._load_context_history()
        snapshot = (
            await self.context_provider.snapshot()
            if self.context_provider is not None
            else None
        )
        system_prompt = build_system_messages(
            system_snapshot=snapshot,
            conversation_summary=summary_text,
            has_self_correction=prep.has_self_correction,
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            *recent_messages,
            {"role": "user", "content": prep.cleaned},
        ]
        tools_schema = self.registry.to_openai_tools()
        tool_results: list[ToolExecutionResult] = []
        pending_list: list[PendingConfirmation] = []

        for _ in range(self.cfg.omniroute.max_tool_iterations):
            self._emit("thinking", AssistantState.THINKING, model=chosen_model)
            try:
                resp = await self.llm.chat_completion(
                    messages,
                    model=chosen_model,
                    tools=tools_schema,
                )
            except OmniRouteError as exc:
                err_msg = f"OmniRoute backend error: {exc}"
                self._emit("error", AssistantState.ERROR, error=err_msg)
                return AgentTurnResult(
                    reply="Sorry, I cannot reach OmniRoute right now. Please check the gateway.",
                    preprocess=prep,
                    model_used=chosen_model,
                    tool_results=tool_results,
                    pending_confirmations=pending_list,
                    error=err_msg,
                )

            if not resp.tool_calls:
                final_text = resp.content.strip()
                self._persist_turn(prep.cleaned, final_text, model=resp.model)
                summarized = await self.maybe_summarize_history()
                self._emit(
                    "reply",
                    AssistantState.IDLE,
                    text=final_text,
                    model=resp.model,
                    latency_ms=resp.latency_ms,
                )
                return AgentTurnResult(
                    reply=final_text,
                    preprocess=prep,
                    model_used=resp.model,
                    tool_results=tool_results,
                    pending_confirmations=pending_list,
                    summarized_count=summarized,
                )

            messages.append(
                {
                    "role": "assistant",
                    "content": resp.content or None,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": tc.arguments_json or json.dumps({}),
                            },
                        }
                        for tc in resp.tool_calls
                    ],
                }
            )

            for tc in resp.tool_calls:
                parsed_args = tc.parsed_arguments()
                self._emit("tool_start", AssistantState.EXECUTING, tool=tc.name, args=parsed_args)
                exec_res = await self.registry.execute(tc.name, parsed_args)
                self._invalidate_snapshot()
                tool_results.append(exec_res)
                if exec_res.pending is not None:
                    pending_list.append(exec_res.pending)
                    self._emit(
                        "confirm_required",
                        AssistantState.CONFIRM_REQUIRED,
                        confirmation_id=exec_res.pending.confirmation_id,
                        summary=exec_res.pending.summary,
                    )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": exec_res.to_llm_content(),
                    }
                )

        fallback_reply = "I hit the tool-call iteration limit before finishing. Please try breaking the request down."
        self._emit("reply", AssistantState.IDLE, text=fallback_reply)
        return AgentTurnResult(
            reply=fallback_reply,
            preprocess=prep,
            model_used=chosen_model,
            tool_results=tool_results,
            pending_confirmations=pending_list,
        )

    def _append_in_memory(self, role: str, content: str) -> None:
        self.history.append({"role": role, "content": content})
        max_len = self.cfg.memory.history_window * 2
        if len(self.history) > max_len:
            self.history = self.history[-max_len:]

    @staticmethod
    def _format_fast_reply(tool_name: str, data: dict[str, Any]) -> str:
        if tool_name == "set_mute":
            return "Audio muted." if data.get("muted") else "Audio unmuted."
        if tool_name == "set_volume":
            return f"Volume set to {data.get('volume_percent')}%."
        if tool_name == "set_brightness":
            return f"Brightness set to {data.get('brightness_percent')}%."
        if tool_name == "switch_workspace":
            return f"Switched to workspace {data.get('workspace')}."
        if tool_name == "launch_app":
            return f"Launched {data.get('launched')}."
        return "Done."
