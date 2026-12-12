from typing import Literal
from pydantic import Field

from src.llm.message.message_type import MessageType
from src.llm.message.message_base import MessageBase


class MessageHuman(MessageBase):
    """A message written by the human in the conversation.
    It carries the question, the request or the follow up that the AI should answer.
    For now its content is plain text only.
    Images or documents can be added later as extra fields when they are needed.
    Every turn of a conversation starts with a message of this type."""

    type: Literal[MessageType.HUMAN] = Field(
        description = "Always MessageType.HUMAN.",
        default = MessageType.HUMAN
    )

    def clone(self) -> MessageHuman:
        return self.model_copy(deep = True)
