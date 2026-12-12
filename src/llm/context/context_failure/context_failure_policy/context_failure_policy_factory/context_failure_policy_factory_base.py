from abc import ABC, abstractmethod

from src.llm.context.context_failure.context_failure_policy.context_failure_policy_type import ContextFailurePolicyType
from src.llm.context.context_failure.context_failure_policy.context_failure_policy_base import ContextFailurePolicyBase


class ContextFailurePolicyFactoryBase(ABC):
    """Common interface for factories that build context policies.
    It turns a ContextFailurePolicyType into a ready to use implementation of ContextFailurePolicyBase.
    Code that works with policies asks the factory instead of importing concrete classes.
    This keeps the choice of a concrete policy in one place.
    Subclasses must implement create and decide how each policy is built."""

    @abstractmethod
    def create(self, type: ContextFailurePolicyType) -> ContextFailurePolicyBase:
        raise NotImplementedError("Must be implemented")
