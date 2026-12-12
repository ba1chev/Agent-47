from abc import ABC, abstractmethod

from src.llm.context.context_operation.context_operation_type import ContextOperationType
from src.llm.context.context_operation.context_operation_base import ContextOperationBase


class ContextOperationFactoryBase(ABC):
    """Common interface for factories that build context operations.
    It turns a ContextOperationType into a ready to use implementation of ContextOperationBase.
    Code that works with operations asks the factory instead of importing concrete classes.
    This keeps the choice of a concrete operation in one place.
    Subclasses must implement create and decide how each operation is built."""

    @abstractmethod
    def create(self, type: ContextOperationType) -> ContextOperationBase:
        raise NotImplementedError("Must be implemented")
