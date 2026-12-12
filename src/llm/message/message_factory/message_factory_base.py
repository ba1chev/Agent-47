from typing import Any
from abc import ABC, abstractmethod

from src.llm.message.message_base import MessageBase


class MessageFactoryBase(ABC):
    """Common interface for objects that rebuild messages from plain data.
    Plain data comes from JSON files, from the chat UI or from any other place that does not keep classes.
    The factory reads the type of the data and returns an instance of the matching message class.
    Validation happens while the message is built, so invalid data fails early.
    Subclasses must implement create and decide how each message type is built."""

    @abstractmethod
    def create(self, data: dict[str, Any]) -> MessageBase:
        raise NotImplementedError("Must be implemented")
