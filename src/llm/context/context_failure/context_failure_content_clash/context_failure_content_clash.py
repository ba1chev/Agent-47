from typing import Literal
from pydantic import Field

from src.llm.context.context_failure.context_failure_type import ContextFailureType
from src.llm.context.context_failure.context_failure_base import ContextFailureBase


class ContextFailureContentClash(ContextFailureBase):
    """The content clash failure of a context.
    It happens when parts of the context contradict each other.
    Its message ids point to the messages that contradict each other.
    It only describes the problem, while ContextFailurePolicyContentClash decides how to handle it.
    It is built by the failure factory from ContextFailureType.CONTENT_CLASH."""

    type: Literal[ContextFailureType.CONTENT_CLASH] = Field(
        description = "Always ContextFailureType.CONTENT_CLASH.",
        default = ContextFailureType.CONTENT_CLASH
    )

    def clone(self) -> ContextFailureContentClash:
        return self.model_copy(deep = True)
