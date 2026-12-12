from src.context.context_config import ContextConfig
from src.context.context_operation.context_operation_manager import ContextOperationManager


class ContextFailureManager:
    @staticmethod
    def manage(config: ContextConfig) -> bool:
        operation_manager = ContextOperationManager().
