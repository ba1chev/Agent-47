from typing import Literal
from pydantic import Field

from src.llm.context.context_failure.context_failure_type import ContextFailureType
from src.llm.context.context_failure.context_failure_base import ContextFailureBase


class ContextFailureContentPoisoning(ContextFailureBase):
    """The content poisoning failure of a context.
    It happens when a hallucination or an error gets into the context and is repeated later.
    Its message ids point to the messages that carry the wrong information.
    It only describes the problem, while ContextFailurePolicyContentPoisoning decides how to handle it.
    It is built by the failure factory from ContextFailureType.CONTENT_POISONING."""

    type: Literal[ContextFailureType.CONTENT_POISONING] = Field(
        description = "Always ContextFailureType.CONTENT_POISONING.",
        default = ContextFailureType.CONTENT_POISONING
    )

    def clone(self) -> ContextFailureContentPoisoning:
        return self.model_copy(deep = True)
