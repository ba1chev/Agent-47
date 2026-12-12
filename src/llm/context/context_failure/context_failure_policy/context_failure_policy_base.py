from abc import ABC, abstractmethod
from pydantic import BaseModel, ConfigDict, Field

from src.llm.context.context_failure.context_failure_type import ContextFailureType
from src.llm.context.context_operation.context_operation_base import ContextOperationBase
from src.llm.context.context_failure.context_failure_policy.context_failure_policy_type import ContextFailurePolicyType


class ContextFailurePolicyBase(ABC, BaseModel):
    """Common base for every policy that handles a context failure.
    A policy decides what happens to the context once its failure is found.
    It does that through a list of operations that run one after another.
    Every policy says which kind of failure it handles, so it can only be paired with the right one.
    The operations can be replaced when the policy is created, which makes it easy to compare strategies."""

    model_config = ConfigDict(arbitrary_types_allowed = True)

    type: ContextFailurePolicyType = Field(
        description = "Kind of the policy. Each subclass fixes it to its own member."
    )
    failure_type: ContextFailureType = Field(
        description = "Kind of failure the policy handles. Each subclass fixes it to its own member."
    )
    operations: list[ContextOperationBase] = Field(
        description = "Operations that run in order when the failure is found.",
        default_factory = list
    )

    @abstractmethod
    def clone(self) -> ContextFailurePolicyBase:
        raise NotImplementedError("Must be implemented")
