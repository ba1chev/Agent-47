from typing import Literal
from pydantic import Field

from src.llm.context.context_failure.context_failure_type import ContextFailureType
from src.llm.context.context_failure.context_failure_base import ContextFailureBase


class ContextFailureContentConfusion(ContextFailureBase):
    """The content confusion failure of a context.
    It happens when irrelevant content in the context leads the model to a worse answer.
    Its message ids point to the messages with irrelevant content.
    It only describes the problem, while ContextFailurePolicyContentConfusion decides how to handle it.
    It is built by the failure factory from ContextFailureType.CONTENT_CONFUSION."""

    type: Literal[ContextFailureType.CONTENT_CONFUSION] = Field(
        description = "Always ContextFailureType.CONTENT_CONFUSION.",
        default = ContextFailureType.CONTENT_CONFUSION
    )

    def clone(self) -> ContextFailureContentConfusion:
        return self.model_copy(deep = True)
