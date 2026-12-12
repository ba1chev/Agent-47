from src.llm.message.message_base import MessageBase
from src.llm.context.context_config import ContextConfig
from src.llm.context.context_failure.context_failure_base import ContextFailureBase
from src.llm.context.context_operation.context_operation_manager import ContextOperationManager


class ContextFailureManager:
    """Entry point for handling failures in a context.
    It reads the context config and collects the policies that are set in it.
    Fields left empty in the config are skipped, so those failures are not handled.
    The messages, the failures and the collected policies are passed to the operation manager, which runs the operations.
    It does not change the messages itself, it only decides what has to be handled."""

    @staticmethod
    def manage(config: ContextConfig, messages: list[MessageBase], failures: list[ContextFailureBase]) -> list[MessageBase]:
        policies = [policy for policy in dict(config).values() if policy is not None]
        return ContextOperationManager.manage(messages, failures, policies)
