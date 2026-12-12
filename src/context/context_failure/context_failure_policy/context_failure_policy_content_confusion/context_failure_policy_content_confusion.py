from src.context.context_failure.context_failure_policy.context_failure_policy_base import ContextFailurePolicyBase


class ContextFailurePolicyContentConfusion(ContextFailurePolicyBase):
    """The policy that handles the content confusion failure of a context.
    That failure happens when irrelevant content in the context leads the model to a worse answer.
    The policy decides how the context is changed once the failure is detected.
    It is built by the policy factory from ContextFailurePolicyType.CONTENT_CONFUSION.
    Its handling logic will be added here later."""

    pass
