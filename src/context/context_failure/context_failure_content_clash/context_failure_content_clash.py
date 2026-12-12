from src.context.context_failure.context_failure_base import ContextFailureBase


class ContextFailureContentClash(ContextFailureBase):
    """The content clash failure of a context.
    It happens when parts of the context contradict each other.
    This class describes the failure, while handling it is the job of its policy.
    It is built by the failure factory from ContextFailureType.CONTENT_CLASH.
    Its detection logic will be added here later."""

    pass
