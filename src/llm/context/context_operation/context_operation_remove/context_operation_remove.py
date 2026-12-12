from src.llm.message.message_base import MessageBase
from src.llm.context.context_failure.context_failure_base import ContextFailureBase
from src.llm.context.context_operation.context_operation_type import ContextOperationType
from src.llm.context.context_operation.context_operation_base import ContextOperationBase


class ContextOperationRemove(ContextOperationBase):
    """Removes every message that the failure points to.
    It suits failures where the content itself is the problem, such as poisoning or confusion.
    Messages that are not listed in the failure stay in the same order.
    It has no settings of its own.
    It is built by the operation factory from ContextOperationType.REMOVE."""

    def get_type(self) -> ContextOperationType:
        return ContextOperationType.REMOVE

    def apply(self, messages: list[MessageBase], failure: ContextFailureBase) -> list[MessageBase]:
        return [message for message in messages if message.id not in failure.message_ids]

    def clone(self) -> ContextOperationRemove:
        return ContextOperationRemove()
