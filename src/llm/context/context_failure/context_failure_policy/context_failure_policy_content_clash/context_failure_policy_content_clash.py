from typing import Literal
from pydantic import Field

from src.llm.context.context_failure.context_failure_type import ContextFailureType
from src.llm.context.context_operation.context_operation_base import ContextOperationBase
from src.llm.context.context_failure.context_failure_policy.context_failure_policy_type import ContextFailurePolicyType
from src.llm.context.context_failure.context_failure_policy.context_failure_policy_base import ContextFailurePolicyBase
from src.llm.context.context_operation.context_operation_keep_latest.context_operation_keep_latest import ContextOperationKeepLatest


class ContextFailurePolicyContentClash(ContextFailurePolicyBase):
    """The policy that handles the content clash failure of a context.
    That failure happens when parts of the context contradict each other.
    By default it keeps only the latest of the clashing messages through ContextOperationKeepLatest.
    It can only be paired with ContextFailureContentClash, because its failure type is fixed.
    It is built by the policy factory from ContextFailurePolicyType.CONTENT_CLASH."""

    type: Literal[ContextFailurePolicyType.CONTENT_CLASH] = Field(
        description = "Always ContextFailurePolicyType.CONTENT_CLASH.",
        default = ContextFailurePolicyType.CONTENT_CLASH
    )
    failure_type: Literal[ContextFailureType.CONTENT_CLASH] = Field(
        description = "Always ContextFailureType.CONTENT_CLASH.",
        default = ContextFailureType.CONTENT_CLASH
    )
    operations: list[ContextOperationBase] = Field(
        description = "Operations that run in order when the failure is found. By default ContextOperationKeepLatest.",
        default_factory = lambda: [ContextOperationKeepLatest()]
    )

    def clone(self) -> ContextFailurePolicyContentClash:
        return self.model_copy(deep = True)
