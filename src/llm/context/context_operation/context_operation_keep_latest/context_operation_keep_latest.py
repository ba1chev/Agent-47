from src.llm.message.message_base import MessageBase
from src.llm.context.context_failure.context_failure_base import ContextFailureBase
from src.llm.context.context_operation.context_operation_type import ContextOperationType
from src.llm.context.context_operation.context_operation_base import ContextOperationBase


class ContextOperationKeepLatest(ContextOperationBase):
    """Keeps only the latest of the messages that the failure points to.
    It suits a clash, where several messages say different things and the newest one is trusted.
    The latest message is the one that comes last in the conversation.
    Messages that are not listed in the failure stay in the same order.
    It is built by the operation factory from ContextOperationType.KEEP_LATEST."""

    def get_type(self) -> ContextOperationType:
        return ContextOperationType.KEEP_LATEST

    def apply(self, messages: list[MessageBase], failure: ContextFailureBase) -> list[MessageBase]:
        self._trace.start(f"Keeping only the latest of the {len(failure.message_ids)} messages of the {failure.type.value} failure", failure = failure)
        ids = [message.id for message in messages if message.id in failure.message_ids]
        result = [message for message in messages if message.id not in ids[:-1]]
        self._trace.end(f"Removed {len(messages) - len(result)} of {len(messages)} messages", removed = ids[:-1])
        return result

    def clone(self) -> ContextOperationKeepLatest:
        return ContextOperationKeepLatest()
