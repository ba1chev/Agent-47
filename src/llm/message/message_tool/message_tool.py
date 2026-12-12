from pydantic import Field
from typing import Literal

from src.llm.message.message_type import MessageType
from src.llm.message.message_base import MessageBase


class MessageTool(MessageBase):
    """The result of running a tool that the AI asked for.
    Its content is what the tool returned, turned into text the model can read.
    It is linked to the original request through the id of the tool call.
    A failed tool still produces a message, marked as an error, so the model can react to the failure.
    Every tool call in an AI message must be answered by exactly one tool message."""

    type: Literal[MessageType.TOOL] = Field(
        description = "Always MessageType.TOOL.",
        default = MessageType.TOOL
    )
    tool_call_id: str = Field(
        description = "Id of the tool call this message answers."
    )
    is_error: bool = Field(
        description = "True when the tool failed and the content describes the error.",
        default = False
    )

    def clone(self) -> MessageTool:
        return self.model_copy(deep = True)
