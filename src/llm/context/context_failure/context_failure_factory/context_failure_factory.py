from src.llm.context.context_failure.context_failure_type import ContextFailureType
from src.llm.context.context_failure.context_failure_base import ContextFailureBase
from src.llm.context.context_failure.context_failure_factory.context_failure_factory_base import ContextFailureFactoryBase
from src.llm.context.context_failure.context_failure_content_clash.context_failure_content_clash import ContextFailureContentClash
from src.llm.context.context_failure.context_failure_content_confusion.context_failure_content_confusion import ContextFailureContentConfusion
from src.llm.context.context_failure.context_failure_content_poisoning.context_failure_content_poisoning import ContextFailureContentPoisoning
from src.llm.context.context_failure.context_failure_content_distraction.context_failure_content_distraction import ContextFailureContentDistraction


class ContextFailureFactory(ContextFailureFactoryBase):
    """Default factory for all context failures.
    The requested ContextFailureType member selects which failure class is instantiated.
    Each failure is created with its default settings.
    Supporting a new failure means adding a case here for its member.
    An unknown type raises an error instead of silently returning nothing."""

    def create(self, type: ContextFailureType) -> ContextFailureBase:
        match type:
            case ContextFailureType.CONTENT_CLASH:
                return ContextFailureContentClash()
            case ContextFailureType.CONTENT_CONFUSION:
                return ContextFailureContentConfusion()
            case ContextFailureType.CONTENT_POISONING:
                return ContextFailureContentPoisoning()
            case ContextFailureType.CONTENT_DISTRACTION:
                return ContextFailureContentDistraction()
            case _:
                raise ValueError(f"Unsupported context failure type: {type}")
