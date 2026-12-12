from pydantic import Field
from typing import Any, Literal, Optional

from src.llm.message.message_type import MessageType
from src.llm.message.message_base import MessageBase
from src.llm.message.message_ai.message_ai_usage import MessageAIUsage
from src.llm.message.message_ai.message_ai_tool_call import MessageAIToolCall


class MessageAI(MessageBase):
    """A response produced by a model.
    Besides the text it can contain tool calls, a summary of the model's thinking and usage data.
    It also keeps the original response of the provider, because some providers require parts of it back unchanged.
    Thinking blocks of Claude and reasoning items of OpenAI are examples that must be replayed as they were received.
    The original response is not saved to JSON, so it is only available in the session that produced it."""

    type: Literal[MessageType.AI] = Field(
        description = "Always MessageType.AI.",
        default = MessageType.AI
    )
    tool_calls: list[MessageAIToolCall] = Field(
        description = "Tools the model wants to run before it continues. Empty when the model only answers.",
        default_factory = list
    )
    thinking: Optional[str] = Field(
        description = "Readable summary of the model's thinking, when the provider returns one.",
        default = None
    )
    model: Optional[str] = Field(
        description = "ID of the model that produced the response, the value of its ModelType member.",
        default = None
    )
    stop_reason: Optional[str] = Field(
        description = "Why the model stopped, as reported by the provider, for example end_turn or tool_use.",
        default = None
    )
    usage: Optional[MessageAIUsage] = Field(
        description = "Tokens and time the response cost.",
        default = None
    )
    raw: Any = Field(
        description = (
            "Original response object of the provider SDK. Used to replay the message to the same provider "
            "without losing provider specific parts. Excluded from JSON."
        ),
        default = None,
        exclude = True
    )

    def clone(self) -> MessageAI:
        return self.model_copy(deep = True)
