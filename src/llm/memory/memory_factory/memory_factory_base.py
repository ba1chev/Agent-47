from abc import ABC, abstractmethod

from src.llm.memory.memory_type import MemoryType
from src.llm.memory.memory_base import MemoryBase
from src.llm.context.context_window import ContextWindow


class MemoryFactoryBase(ABC):
    """Common interface for objects that build memory instances.
    It turns a MemoryType into a ready to use implementation of MemoryBase.
    Agents ask a factory for a memory instead of constructing memory classes themselves.
    The context window is passed in, because short term memory is built on top of it.
    Subclasses must implement create and decide how each memory type is built."""

    @abstractmethod
    def create(self, type: MemoryType, context_window: ContextWindow) -> MemoryBase:
        raise NotImplementedError("Must be implemented")
