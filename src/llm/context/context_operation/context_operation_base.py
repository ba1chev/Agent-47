from abc import ABC, abstractmethod

from src.llm.message.message_base import MessageBase
from src.llm.context.context_failure.context_failure_base import ContextFailureBase
from src.llm.context.context_operation.context_operation_type import ContextOperationType


class ContextOperationBase(ABC):
    """Common base for every operation that changes a context.
    An operation is a single concrete step, for example removing or trimming messages.
    It receives the messages and the failure it reacts to, and returns a new list of messages.
    The original list is never changed, so the context before and after can be compared.
    Its settings are passed to its constructor, so a policy can hold operations with different settings."""

    @abstractmethod
    def get_type(self) -> ContextOperationType:
        raise NotImplementedError("Must be implemented")

    @abstractmethod
    def apply(self, messages: list[MessageBase], failure: ContextFailureBase) -> list[MessageBase]:
        raise NotImplementedError("Must be implemented")

    @abstractmethod
    def clone(self) -> ContextOperationBase:
        raise NotImplementedError("Must be implemented")
