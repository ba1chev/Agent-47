from abc import ABC, abstractmethod

from src.llm.memory.memory_long_term.memory_long_term_type import MemoryTypeLongTerm
from src.llm.memory.memory_long_term.memory_long_term_base import MemoryLongTermBase


class MemoryLongTermFactoryBase(ABC):
    """Common interface for factories that build long term memories.
    It turns a MemoryTypeLongTerm into a ready to use implementation of MemoryLongTermBase.
    The top level memory factory delegates to it whenever a long term memory is requested.
    Long term memories do not depend on the context window, so it is not passed here.
    Subclasses must implement create and decide how each long term memory is built."""

    @abstractmethod
    def create(self, type: MemoryTypeLongTerm) -> MemoryLongTermBase:
        raise NotImplementedError("Must be implemented")
