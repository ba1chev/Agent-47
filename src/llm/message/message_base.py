from uuid import uuid4
from abc import ABC, abstractmethod
from pydantic import BaseModel, Field
from datetime import datetime, timezone

from src.llm.message.message_type import MessageType


class MessageBase(ABC, BaseModel):
    """Common base for every message in a conversation.
    Messages are plain data and know nothing about any model provider or SDK.
    Converting them to and from the format of a specific provider is the job of the model classes.
    Every message has a type, a unique id, a creation time and a text content.
    Being a pydantic model, a message can be validated, saved as JSON and loaded back."""

    type: MessageType = Field(
        description = "Who the message comes from. Each subclass fixes it to its own member."
    )
    id: str = Field(
        description = "Unique identifier of the message, generated automatically.",
        default_factory = lambda: str(uuid4())
    )
    created_at: datetime = Field(
        description = "Time the message was created, in UTC.",
        default_factory = lambda: datetime.now(timezone.utc)
    )
    content: str = Field(
        description = "Text content of the message. It can be empty, for example when the AI only calls tools.",
        default = ""
    )

    @abstractmethod
    def clone(self) -> MessageBase:
        raise NotImplementedError("Must be implemented")
