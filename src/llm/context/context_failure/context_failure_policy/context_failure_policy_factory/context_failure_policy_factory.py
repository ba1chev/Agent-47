from src.llm.context.context_failure.context_failure_policy.context_failure_policy_type import ContextFailurePolicyType
from src.llm.context.context_failure.context_failure_policy.context_failure_policy_base import ContextFailurePolicyBase
from src.llm.context.context_failure.context_failure_policy.context_failure_policy_factory.context_failure_policy_factory_base import ContextFailurePolicyFactoryBase
from src.llm.context.context_failure.context_failure_policy.context_failure_policy_content_clash.context_failure_policy_content_clash import ContextFailurePolicyContentClash
from src.llm.context.context_failure.context_failure_policy.context_failure_policy_content_confusion.context_failure_policy_content_confusion import ContextFailurePolicyContentConfusion
from src.llm.context.context_failure.context_failure_policy.context_failure_policy_content_poisoning.context_failure_policy_content_poisoning import ContextFailurePolicyContentPoisoning
from src.llm.context.context_failure.context_failure_policy.context_failure_policy_content_distraction.context_failure_policy_content_distraction import ContextFailurePolicyContentDistraction


class ContextFailurePolicyFactory(ContextFailurePolicyFactoryBase):
    """Default factory for all context policies.
    The requested ContextFailurePolicyType member selects which policy class is instantiated.
    Each policy is created with its default settings.
    Supporting a new policy means adding a case here for its member.
    An unknown type raises an error instead of silently returning nothing."""

    def create(self, type: ContextFailurePolicyType) -> ContextFailurePolicyBase:
        match type:
            case ContextFailurePolicyType.CONTENT_CLASH:
                return ContextFailurePolicyContentClash()
            case ContextFailurePolicyType.CONTENT_CONFUSION:
                return ContextFailurePolicyContentConfusion()
            case ContextFailurePolicyType.CONTENT_POISONING:
                return ContextFailurePolicyContentPoisoning()
            case ContextFailurePolicyType.CONTENT_DISTRACTION:
                return ContextFailurePolicyContentDistraction()
            case _:
                raise ValueError(f"Unsupported context policy type: {type}")
