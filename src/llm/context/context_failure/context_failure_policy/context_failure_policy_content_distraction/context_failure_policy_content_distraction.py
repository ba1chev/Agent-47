from typing import Literal
from pydantic import Field

from src.llm.context.context_failure.context_failure_type import ContextFailureType
from src.llm.context.context_operation.context_operation_base import ContextOperationBase
from src.llm.context.context_operation.context_operation_trim.context_operation_trim import ContextOperationTrim
from src.llm.context.context_failure.context_failure_policy.context_failure_policy_type import ContextFailurePolicyType
from src.llm.context.context_failure.context_failure_policy.context_failure_policy_base import ContextFailurePolicyBase


class ContextFailurePolicyContentDistraction(ContextFailurePolicyBase):
    """The policy that handles the content distraction failure of a context.
    That failure happens when the context grows so long that the model focuses on it instead of the task.
    By default it trims the conversation to its most recent messages through ContextOperationTrim.
    It can only be paired with ContextFailureContentDistraction, because its failure type is fixed.
    It is built by the policy factory from ContextFailurePolicyType.CONTENT_DISTRACTION."""

    type: Literal[ContextFailurePolicyType.CONTENT_DISTRACTION] = Field(
        description = "Always ContextFailurePolicyType.CONTENT_DISTRACTION.",
        default = ContextFailurePolicyType.CONTENT_DISTRACTION
    )
    failure_type: Literal[ContextFailureType.CONTENT_DISTRACTION] = Field(
        description = "Always ContextFailureType.CONTENT_DISTRACTION.",
        default = ContextFailureType.CONTENT_DISTRACTION
    )
    operations: list[ContextOperationBase] = Field(
        description = "Operations that run in order when the failure is found. By default ContextOperationTrim.",
        default_factory = lambda: [ContextOperationTrim()]
    )

    def clone(self) -> ContextFailurePolicyContentDistraction:
        return self.model_copy(deep = True)
