from abc import ABC, abstractmethod
from pydantic import BaseModel, Field

from src.llm.context.context_failure.context_failure_type import ContextFailureType


class ContextFailureBase(ABC, BaseModel):
    """Common base for every failure that can be found in a context.
    A failure is plain data that describes a problem, it does not fix anything by itself.
    It points to the messages that cause the problem through their ids.
    Handling the failure is the job of the policy configured for its type.
    Being a pydantic model, a failure can be validated, logged and saved as JSON."""

    type: ContextFailureType = Field(
        description = "Kind of the failure. Each subclass fixes it to its own member."
    )
    message_ids: list[str] = Field(
        description = "Ids of the messages in the context that cause the failure.",
        default_factory = list
    )
    description: str = Field(
        description = "Short explanation of what is wrong, useful in logs and for the policy that handles it.",
        default = ""
    )

    @abstractmethod
    def clone(self) -> ContextFailureBase:
        raise NotImplementedError("Must be implemented")
