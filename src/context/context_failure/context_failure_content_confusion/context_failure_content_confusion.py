from src.context.context_failure.context_failure_base import ContextFailureBase


class ContextFailureContentConfusion(ContextFailureBase):
    """The content confusion failure of a context.
    It happens when irrelevant content in the context leads the model to a worse answer.
    This class describes the failure, while handling it is the job of its policy.
    It is built by the failure factory from ContextFailureType.CONTENT_CONFUSION.
    Its detection logic will be added here later."""

    pass
