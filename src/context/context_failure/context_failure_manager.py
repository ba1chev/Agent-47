from src.context.context_config import ContextConfig
from src.context.context_operation.context_operation_manager import ContextOperationManager


class ContextFailureManager:
    """Entry point for handling failures in a context.
    It reads the context config and collects the policies that are set in it.
    Fields left empty in the config are skipped, so those failures are not handled.
    The collected policies are passed to the operation manager, which runs the operations they need.
    It does not change the context itself, it only decides what has to be handled."""

    @staticmethod
    def manage(config: ContextConfig) -> bool:
        policies = [policy for policy in dict(config).values() if policy is not None]
        return ContextOperationManager.manage(policies)
