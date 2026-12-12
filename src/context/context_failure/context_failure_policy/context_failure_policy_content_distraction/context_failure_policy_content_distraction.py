from typing import Literal
from pydantic import Field

from src.context.context_failure.context_failure_type import ContextFailureType
from src.context.context_failure.context_failure_policy.context_failure_policy_type import ContextFailurePolicyType
from src.context.context_failure.context_failure_policy.context_failure_policy_base import ContextFailurePolicyBase


class ContextFailurePolicyContentDistraction(ContextFailurePolicyBase):
    """The policy that handles the content distraction failure of a context.
    That failure happens when the context grows so long that the model focuses on it instead of the task.
    The policy decides how the context changes once such a failure is found.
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
