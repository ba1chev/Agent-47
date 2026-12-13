from abc import ABC, abstractmethod

from src.llm.trace.trace_type import TraceType
from src.llm.trace.trace_base import TraceBase


class TraceFactoryBase(ABC):
    """Common interface for objects that build trace instances.
    It turns a TraceType into a ready to use implementation of TraceBase.
    Every object that is traced asks a factory for its trace instead of constructing trace classes itself.
    This keeps the choice of a concrete trace in one place.
    Subclasses must implement create and decide how each trace type is built."""

    @abstractmethod
    def create(self, type: TraceType) -> TraceBase:
        raise NotImplementedError("Must be implemented")
