from typing import Literal
from pydantic import Field

from src.llm.context.context_failure.context_failure_type import ContextFailureType
from src.llm.context.context_failure.context_failure_base import ContextFailureBase


class ContextFailureContentDistraction(ContextFailureBase):
    """The content distraction failure of a context.
    It happens when the context grows so long that the model focuses on it instead of the task.
    Its message ids point to the oldest messages that make the context too long.
    It only describes the problem, while ContextFailurePolicyContentDistraction decides how to handle it.
    It is built by the failure factory from ContextFailureType.CONTENT_DISTRACTION."""

    type: Literal[ContextFailureType.CONTENT_DISTRACTION] = Field(
        description = "Always ContextFailureType.CONTENT_DISTRACTION.",
        default = ContextFailureType.CONTENT_DISTRACTION
    )

    def clone(self) -> ContextFailureContentDistraction:
        return self.model_copy(deep = True)
