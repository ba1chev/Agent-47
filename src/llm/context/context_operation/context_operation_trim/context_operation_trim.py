from src.llm.message.message_base import MessageBase
from src.llm.context.context_failure.context_failure_base import ContextFailureBase
from src.llm.context.context_operation.context_operation_type import ContextOperationType
from src.llm.context.context_operation.context_operation_base import ContextOperationBase


class ContextOperationTrim(ContextOperationBase):
    """Keeps only the most recent messages and drops the older ones.
    It suits distraction, where the context has grown so long that the model loses the task.
    The number of messages to keep is passed to its constructor as max_messages.
    It does not look at the failure, it only looks at the length of the conversation.
    It is built by the operation factory from ContextOperationType.TRIM."""

    def __init__(self, max_messages: int = 20) -> None:
        super().__init__()
        self._max_messages: int = max_messages

    def get_type(self) -> ContextOperationType:
        return ContextOperationType.TRIM

    def apply(self, messages: list[MessageBase], failure: ContextFailureBase) -> list[MessageBase]:
        self._trace.start(f"Trimming the history to the last {self._max_messages} messages because of the {failure.type.value} failure", failure = failure)
        result = messages[max(len(messages) - self._max_messages, 0):]
        self._trace.end(f"Removed {len(messages) - len(result)} of {len(messages)} messages")
        return result

    def clone(self) -> ContextOperationTrim:
        return ContextOperationTrim(self._max_messages)
