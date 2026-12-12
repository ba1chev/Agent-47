from typing import Literal
from pydantic import Field

from src.llm.context.context_failure.context_failure_type import ContextFailureType
from src.llm.context.context_operation.context_operation_base import ContextOperationBase
from src.llm.context.context_operation.context_operation_remove.context_operation_remove import ContextOperationRemove
from src.llm.context.context_failure.context_failure_policy.context_failure_policy_type import ContextFailurePolicyType
from src.llm.context.context_failure.context_failure_policy.context_failure_policy_base import ContextFailurePolicyBase


class ContextFailurePolicyContentConfusion(ContextFailurePolicyBase):
    """The policy that handles the content confusion failure of a context.
    That failure happens when irrelevant content in the context leads the model to a worse answer.
    By default it removes the irrelevant messages through ContextOperationRemove.
    It can only be paired with ContextFailureContentConfusion, because its failure type is fixed.
    It is built by the policy factory from ContextFailurePolicyType.CONTENT_CONFUSION."""

    type: Literal[ContextFailurePolicyType.CONTENT_CONFUSION] = Field(
        description = "Always ContextFailurePolicyType.CONTENT_CONFUSION.",
        default = ContextFailurePolicyType.CONTENT_CONFUSION
    )
    failure_type: Literal[ContextFailureType.CONTENT_CONFUSION] = Field(
        description = "Always ContextFailureType.CONTENT_CONFUSION.",
        default = ContextFailureType.CONTENT_CONFUSION
    )
    operations: list[ContextOperationBase] = Field(
        description = "Operations that run in order when the failure is found. By default ContextOperationRemove.",
        default_factory = lambda: [ContextOperationRemove()]
    )

    def clone(self) -> ContextFailurePolicyContentConfusion:
        return self.model_copy(deep = True)
