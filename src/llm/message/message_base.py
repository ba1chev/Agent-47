from typing import Any
from uuid import uuid4
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pydantic import BaseModel, Field, PrivateAttr

from src.llm.trace.trace_type import TraceType
from src.llm.message.message_type import MessageType
from src.llm.trace.trace_factory.trace_factory import TraceFactory
from src.llm.trace.trace_message.trace_message import TraceMessage


class MessageBase(ABC, BaseModel):
    """Common base for every message in a conversation.
    Messages are plain data and know nothing about any model provider or SDK.
    Converting them to and from the format of a specific provider is the job of the model classes.
    Every message has a type, a unique id, a creation time and a text content.
    Being a pydantic model, a message can be validated, saved as JSON and loaded back.
    Every message has its own trace as a private attribute, which records its creation, is returned by get_trace and is left out when messages are compared."""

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
    _trace: TraceMessage = PrivateAttr(
        default_factory = lambda: TraceFactory().create(TraceType.TRACE_MESSAGE)
    )

    def model_post_init(self, context: Any, /) -> None:
        self._trace.start(f"Creating the {self.type.value} message {self.id}", content = self.content)
        self._trace.end(f"The {self.type.value} message holds {len(self.content)} characters")

    def __eq__(self, other: object) -> bool:
        return type(self) is type(other) and self.__dict__ == other.__dict__

    def get_trace(self) -> TraceMessage:
        return self._trace

    @abstractmethod
    def clone(self) -> MessageBase:
        raise NotImplementedError("Must be implemented")
