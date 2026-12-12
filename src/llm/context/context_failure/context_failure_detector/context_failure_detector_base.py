from abc import ABC, abstractmethod

from src.llm.message.message_base import MessageBase
from src.llm.context.context_failure.context_failure_base import ContextFailureBase
from src.llm.context.context_failure.context_failure_detector.context_failure_detector_type import ContextFailureDetectorType


class ContextFailureDetectorBase(ABC):
    """Common base for every detector that finds failures in a context.
    A detector looks at all messages of the context and reports the failures it finds.
    It only describes what is wrong, handling the failures is the job of the policies.
    Detectors range from cheap checks such as counting tokens to expensive ones that ask a model.
    Its settings are passed to its constructor, so the same detector can be tried with different settings."""

    @abstractmethod
    def get_type(self) -> ContextFailureDetectorType:
        raise NotImplementedError("Must be implemented")

    @abstractmethod
    def detect(self, messages: list[MessageBase]) -> list[ContextFailureBase]:
        raise NotImplementedError("Must be implemented")

    @abstractmethod
    def clone(self) -> ContextFailureDetectorBase:
        raise NotImplementedError("Must be implemented")
