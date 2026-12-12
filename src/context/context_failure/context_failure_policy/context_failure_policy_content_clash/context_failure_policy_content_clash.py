from src.context.context_failure.context_failure_policy.context_failure_policy_base import ContextFailurePolicyBase


class ContextFailurePolicyContentClash(ContextFailurePolicyBase):
    """The policy that handles the content clash failure of a context.
    That failure happens when parts of the context contradict each other.
    The policy decides how the context is changed once the failure is detected.
    It is built by the policy factory from ContextFailurePolicyType.CONTENT_CLASH.
    Its handling logic will be added here later."""

    pass
