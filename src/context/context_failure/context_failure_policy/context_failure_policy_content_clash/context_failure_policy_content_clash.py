from typing import Literal
from pydantic import Field

from src.context.context_failure.context_failure_type import ContextFailureType
from src.context.context_failure.context_failure_policy.context_failure_policy_type import ContextFailurePolicyType
from src.context.context_failure.context_failure_policy.context_failure_policy_base import ContextFailurePolicyBase


class ContextFailurePolicyContentClash(ContextFailurePolicyBase):
    """The policy that handles the content clash failure of a context.
    That failure happens when parts of the context contradict each other.
    The policy decides how the context changes once such a failure is found.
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
