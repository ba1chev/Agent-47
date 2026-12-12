from abc import ABC, abstractmethod

from src.llm.message.message_base import MessageBase


class MemoryBase(ABC):
    """Common interface for everything an agent remembers.
    A memory decides which messages the agent can recall at a given moment.
    Agents depend on this interface, so one kind of memory can be swapped for another without changing agent logic.
    Each kind of memory has its own subclass, for example short term memory for the current conversation.
    Subclasses must implement get_messages and clone."""

    @abstractmethod
    def get_messages(self) -> list[MessageBase]:
        raise NotImplementedError("Must be implemented")

    @abstractmethod
    def clone(self) -> MemoryBase:
        raise NotImplementedError("Must be implemented")
