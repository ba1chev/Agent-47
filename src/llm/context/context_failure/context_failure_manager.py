from src.llm.message.message_base import MessageBase
from src.llm.context.context_config import ContextConfig
from src.llm.context.context_operation.context_operation_manager import ContextOperationManager
from src.llm.context.context_failure.context_failure_policy.context_failure_policy_base import ContextFailurePolicyBase
from src.llm.context.context_failure.context_failure_detector.context_failure_detector_base import ContextFailureDetectorBase


class ContextFailureManager:
    """Entry point for finding and handling failures in a context.
    It reads the context config and collects the detectors and the policies that are set in it.
    The detectors look at all messages, the fixed ones included, and report the failures they find.
    The history, the failures and the policies are then passed to the operation manager, which runs the operations.
    Only the history is changed, so the fixed messages always stay as they are."""

    @staticmethod
    def manage(config: ContextConfig, fixed_messages: list[MessageBase], history: list[MessageBase]) -> list[MessageBase]:
        values = dict(config).values()
        detectors = [value for value in values if isinstance(value, ContextFailureDetectorBase)]
        policies = [value for value in values if isinstance(value, ContextFailurePolicyBase)]
        failures = [failure for detector in detectors for failure in detector.detect(fixed_messages + history)]
        return ContextOperationManager.manage(history, failures, policies)
