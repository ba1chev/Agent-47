from src.llm.context.context_failure.context_failure_detector.context_failure_detector_type import ContextFailureDetectorType
from src.llm.context.context_failure.context_failure_detector.context_failure_detector_base import ContextFailureDetectorBase
from src.llm.context.context_failure.context_failure_detector.context_failure_detector_factory.context_failure_detector_factory_base import ContextFailureDetectorFactoryBase
from src.llm.context.context_failure.context_failure_detector.context_failure_detector_content_poisoning.context_failure_detector_content_poisoning import ContextFailureDetectorContentPoisoning
from src.llm.context.context_failure.context_failure_detector.context_failure_detector_content_distraction.context_failure_detector_content_distraction import ContextFailureDetectorContentDistraction


class ContextFailureDetectorFactory(ContextFailureDetectorFactoryBase):
    """Default factory for all context failure detectors.
    The requested ContextFailureDetectorType member selects which detector class is instantiated.
    Each detector is created with its default settings.
    Supporting a new detector means adding a case here for its member.
    An unknown type raises an error instead of silently returning nothing."""

    def create(self, type: ContextFailureDetectorType) -> ContextFailureDetectorBase:
        match type:
            case ContextFailureDetectorType.CONTENT_POISONING:
                return ContextFailureDetectorContentPoisoning()
            case ContextFailureDetectorType.CONTENT_DISTRACTION:
                return ContextFailureDetectorContentDistraction()
            case _:
                raise ValueError(f"Unsupported context failure detector type: {type}")
