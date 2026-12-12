from src.context.context_failure.context_failure_base import ContextFailureBase


class ContextFailureContentPoisoning(ContextFailureBase):
    """The content poisoning failure of a context.
    It happens when a hallucination or an error gets into the context and is repeated later.
    This class describes the failure, while handling it is the job of its policy.
    It is built by the failure factory from ContextFailureType.CONTENT_POISONING.
    Its detection logic will be added here later."""

    pass
