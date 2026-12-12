from src.context.context_failure.context_failure_base import ContextFailureBase


class ContextFailureContentDistraction(ContextFailureBase):
    """The content distraction failure of a context.
    It happens when the context grows so long that the model focuses on it instead of the task.
    This class describes the failure, while handling it is the job of its policy.
    It is built by the failure factory from ContextFailureType.CONTENT_DISTRACTION.
    Its detection logic will be added here later."""

    pass
