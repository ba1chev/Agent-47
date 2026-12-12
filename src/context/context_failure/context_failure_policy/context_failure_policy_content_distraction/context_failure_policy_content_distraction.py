from src.context.context_failure.context_failure_policy.context_failure_policy_base import ContextFailurePolicyBase


class ContextFailurePolicyContentDistraction(ContextFailurePolicyBase):
    """The policy that handles the content distraction failure of a context.
    That failure happens when the context grows so long that the model focuses on it instead of the task.
    The policy decides how the context is changed once the failure is detected.
    It is built by the policy factory from ContextFailurePolicyType.CONTENT_DISTRACTION.
    Its handling logic will be added here later."""

    pass
