from abc import ABC, abstractmethod

from src.llm.trace.trace_type import TraceType
from src.llm.message.message_base import MessageBase
from src.llm.trace.trace_memory.trace_memory import TraceMemory
from src.llm.trace.trace_factory.trace_factory import TraceFactory


class MemoryBase(ABC):
    """Common interface for everything an agent remembers.
    A memory decides which messages the agent can recall at a given moment.
    Agents depend on this interface, so one kind of memory can be swapped for another without changing agent logic.
    Each kind of memory has its own subclass, for example short term memory for the current conversation.
    Every memory has its own trace, which records what it recalls, saves and loads, and get_trace returns it.
    Subclasses must implement get_messages and clone."""

    def __init__(self) -> None:
        self._trace: TraceMemory = TraceFactory().create(TraceType.TRACE_MEMORY)

    def get_trace(self) -> TraceMemory:
        return self._trace

    @abstractmethod
    def get_messages(self) -> list[MessageBase]:
        raise NotImplementedError("Must be implemented")

    @abstractmethod
    def clone(self) -> MemoryBase:
        raise NotImplementedError("Must be implemented")
