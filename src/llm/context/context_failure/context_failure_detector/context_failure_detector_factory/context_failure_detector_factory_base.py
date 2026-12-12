from abc import ABC, abstractmethod

from src.llm.context.context_failure.context_failure_detector.context_failure_detector_type import ContextFailureDetectorType
from src.llm.context.context_failure.context_failure_detector.context_failure_detector_base import ContextFailureDetectorBase


class ContextFailureDetectorFactoryBase(ABC):
    """Common interface for factories that build context failure detectors.
    It turns a ContextFailureDetectorType into a ready to use implementation of ContextFailureDetectorBase.
    Code that works with detectors asks the factory instead of importing concrete classes.
    This keeps the choice of a concrete detector in one place.
    Subclasses must implement create and decide how each detector is built."""

    @abstractmethod
    def create(self, type: ContextFailureDetectorType) -> ContextFailureDetectorBase:
        raise NotImplementedError("Must be implemented")
