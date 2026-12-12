from typing import Literal
from pydantic import Field

from src.context.context_failure.context_failure_type import ContextFailureType
from src.context.context_failure.context_failure_policy.context_failure_policy_type import ContextFailurePolicyType
from src.context.context_failure.context_failure_policy.context_failure_policy_base import ContextFailurePolicyBase


class ContextFailurePolicyContentPoisoning(ContextFailurePolicyBase):
    """The policy that handles the content poisoning failure of a context.
    That failure happens when a hallucination or an error gets into the context and is repeated later.
    The policy decides how the context changes once such a failure is found.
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
