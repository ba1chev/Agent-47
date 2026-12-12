from typing import Literal
from pydantic import Field

from src.llm.message.message_type import MessageType
from src.llm.message.message_base import MessageBase


class MessageSystem(MessageBase):
    """Instructions that set how the AI should behave for the whole conversation.
    It usually comes first and describes the role, the rules and the tone of the AI.
    Some providers take it as a separate parameter instead of a regular message.
    The model classes take care of that difference when they convert the conversation.
    Its content is written by the developer, not by the human in the conversation."""

    type: Literal[MessageType.SYSTEM] = Field(
        description = "Always MessageType.SYSTEM.",
        default = MessageType.SYSTEM
    )

    def clone(self) -> MessageSystem:
        return self.model_copy(deep = True)
