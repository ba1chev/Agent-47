from src.llm.message.message_base import MessageBase
from src.llm.context.context_failure.context_failure_base import ContextFailureBase
from src.llm.context.context_failure.context_failure_policy.context_failure_policy_base import ContextFailurePolicyBase


class ContextOperationManager:
    """Runs the operations that the context failure policies need.
    It receives the messages, the failures found in them and the policies from the context config.
    Each failure is paired with the policy that handles its type, and the operations of that policy run in order.
    Failures without a policy are skipped, so the messages they point to stay unchanged.
    It returns a new list of messages and never changes the list it receives."""

    @staticmethod
    def manage(messages: list[MessageBase], failures: list[ContextFailureBase], policies: list[ContextFailurePolicyBase]) -> list[MessageBase]:
        policies_by_failure = {policy.failure_type: policy for policy in policies}
        for failure in failures:
            if failure.type in policies_by_failure:
                for operation in policies_by_failure[failure.type].operations:
                    messages = operation.apply(messages, failure)
        return messages
