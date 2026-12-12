from typing import Literal
from pydantic import Field

from src.llm.context.context_failure.context_failure_type import ContextFailureType
from src.llm.context.context_operation.context_operation_base import ContextOperationBase
from src.llm.context.context_operation.context_operation_remove.context_operation_remove import ContextOperationRemove
from src.llm.context.context_failure.context_failure_policy.context_failure_policy_type import ContextFailurePolicyType
from src.llm.context.context_failure.context_failure_policy.context_failure_policy_base import ContextFailurePolicyBase


class ContextFailurePolicyContentPoisoning(ContextFailurePolicyBase):
    """The policy that handles the content poisoning failure of a context.
    That failure happens when a hallucination or an error gets into the context and is repeated later.
    By default it removes the messages with the wrong information through ContextOperationRemove.
    It can only be paired with ContextFailureContentPoisoning, because its failure type is fixed.
    It is built by the policy factory from ContextFailurePolicyType.CONTENT_POISONING."""

    type: Literal[ContextFailurePolicyType.CONTENT_POISONING] = Field(
        description = "Always ContextFailurePolicyType.CONTENT_POISONING.",
        default = ContextFailurePolicyType.CONTENT_POISONING
    )
    failure_type: Literal[ContextFailureType.CONTENT_POISONING] = Field(
        description = "Always ContextFailureType.CONTENT_POISONING.",
        default = ContextFailureType.CONTENT_POISONING
    )
    operations: list[ContextOperationBase] = Field(
        description = "Operations that run in order when the failure is found. By default ContextOperationRemove.",
        default_factory = lambda: [ContextOperationRemove()]
    )

    def clone(self) -> ContextFailurePolicyContentPoisoning:
        return self.model_copy(deep = True)
