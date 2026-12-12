from src.context.context_failure.context_failure_policy.context_failure_policy_base import ContextFailurePolicyBase


class ContextFailurePolicyContentPoisoning(ContextFailurePolicyBase):
    """The policy that handles the content poisoning failure of a context.
    That failure happens when a hallucination or an error gets into the context and is repeated later.
    The policy decides how the context is changed once the failure is detected.
    It is built by the policy factory from ContextFailurePolicyType.CONTENT_POISONING.
    Its handling logic will be added here later."""

    pass
