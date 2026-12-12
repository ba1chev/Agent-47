from abc import abstractmethod

from src.llm.memory.memory_base import MemoryBase
from src.llm.message.message_base import MessageBase


class MemoryLongTermBase(MemoryBase):
    """Common base for every long term memory.
    Long term memory keeps messages after the conversation ends, so the agent can recall them later.
    Unlike short term memory it is written to explicitly, because not every message is worth keeping.
    It groups the long term memories so the long term factory can return any of them under one type.
    Subclasses implement add, get_messages and clone."""

    @abstractmethod
    def add(self, message: MessageBase) -> None:
        raise NotImplementedError("Must be implemented")
