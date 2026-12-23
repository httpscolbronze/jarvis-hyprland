"""OmniRoute OpenAI-compatible LLM gateway client and agent loop."""

from jarvis.llm.agent import AgentTurnResult, JarvisAgent
from jarvis.llm.omniroute import (
    ChatCompletionResponse,
    OmniRouteClient,
    OmniRouteError,
    OmniRouteHealth,
    ToolCall,
)

__all__ = [
    "AgentTurnResult",
    "ChatCompletionResponse",
    "JarvisAgent",
    "OmniRouteClient",
    "OmniRouteError",
    "OmniRouteHealth",
    "ToolCall",
]
