from src.context.context_operation.context_operation_type import ContextOperationType
from src.context.context_operation.context_operation_base import ContextOperationBase
from src.context.context_operation.context_operation_factory.context_operation_factory_base import ContextOperationFactoryBase


class ContextOperationFactory(ContextOperationFactoryBase):
    """Default factory for all context operations.
    The requested ContextOperationType member selects which operation class is instantiated.
    No operations exist yet, so every type is rejected for now.
    Supporting a new operation means adding a case here for its member.
    An unknown type raises an error instead of silently returning nothing."""

    def create(self, type: ContextOperationType) -> ContextOperationBase:
        match type:
            case _:
                raise ValueError(f"Unsupported context operation type: {type}")
