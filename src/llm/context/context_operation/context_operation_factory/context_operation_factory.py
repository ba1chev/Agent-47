from src.llm.context.context_operation.context_operation_type import ContextOperationType
from src.llm.context.context_operation.context_operation_base import ContextOperationBase
from src.llm.context.context_operation.context_operation_trim.context_operation_trim import ContextOperationTrim
from src.llm.context.context_operation.context_operation_remove.context_operation_remove import ContextOperationRemove
from src.llm.context.context_operation.context_operation_factory.context_operation_factory_base import ContextOperationFactoryBase
from src.llm.context.context_operation.context_operation_keep_latest.context_operation_keep_latest import ContextOperationKeepLatest


class ContextOperationFactory(ContextOperationFactoryBase):
    """Default factory for all context operations.
    The requested ContextOperationType member selects which operation class is instantiated.
    Each operation is created with its default settings.
    Supporting a new operation means adding a case here for its member.
    An unknown type raises an error instead of silently returning nothing."""

    def create(self, type: ContextOperationType) -> ContextOperationBase:
        match type:
            case ContextOperationType.REMOVE:
                return ContextOperationRemove()
            case ContextOperationType.KEEP_LATEST:
                return ContextOperationKeepLatest()
            case ContextOperationType.TRIM:
                return ContextOperationTrim()
            case _:
                raise ValueError(f"Unsupported context operation type: {type}")
