from abc import ABC
from pydantic import BaseModel, Field

from src.context.context_failure.context_failure_type import ContextFailureType
from src.context.context_failure.context_failure_policy.context_failure_policy_type import ContextFailurePolicyType


class ContextFailurePolicyBase(ABC, BaseModel):
    """Common base for every policy that handles a context failure.
    A policy decides what happens to the context once its failure is found.
    Every policy says which kind of failure it handles, so it can only be paired with the right one.
    Different policies for the same failure can be swapped to compare strategies.
    Being a pydantic model, a policy can be part of the context config and saved as JSON."""

    type: ContextFailurePolicyType = Field(
        description = "Kind of the policy. Each subclass fixes it to its own member."
    )
    failure_type: ContextFailureType = Field(
        description = "Kind of failure the policy handles. Each subclass fixes it to its own member."
    )
