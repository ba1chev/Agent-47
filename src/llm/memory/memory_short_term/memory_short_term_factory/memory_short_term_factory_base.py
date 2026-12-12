from abc import ABC, abstractmethod

from src.llm.context.context_window import ContextWindow
from src.llm.memory.memory_short_term.memory_short_term_type import MemoryTypeShortTerm
from src.llm.memory.memory_short_term.memory_short_term_base import MemoryShortTermBase


class MemoryShortTermFactoryBase(ABC):
    """Common interface for factories that build short term memories.
    It turns a MemoryTypeShortTerm into a ready to use implementation of MemoryShortTermBase.
    The top level memory factory delegates to it whenever a short term memory is requested.
    Keeping it separate means the short term specific setup stays inside the short term package.
    Subclasses must implement create and decide how each short term memory is built."""

    @abstractmethod
    def create(self, type: MemoryTypeShortTerm, context_window: ContextWindow) -> MemoryShortTermBase:
        raise NotImplementedError("Must be implemented")
