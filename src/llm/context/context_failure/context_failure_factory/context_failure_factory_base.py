from abc import ABC, abstractmethod

from src.llm.context.context_failure.context_failure_type import ContextFailureType
from src.llm.context.context_failure.context_failure_base import ContextFailureBase


class ContextFailureFactoryBase(ABC):
    """Common interface for factories that build context failures.
    It turns a ContextFailureType into a ready to use implementation of ContextFailureBase.
    Code that works with failures asks the factory instead of importing concrete classes.
    This keeps the choice of a concrete failure in one place.
    Subclasses must implement create and decide how each failure is built."""

    @abstractmethod
    def create(self, type: ContextFailureType) -> ContextFailureBase:
        raise NotImplementedError("Must be implemented")
