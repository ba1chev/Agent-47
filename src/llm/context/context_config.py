from typing import Optional
from pydantic import BaseModel, ConfigDict, Field

from src.llm.context.context_failure.context_failure_policy.context_failure_policy_content_clash.context_failure_policy_content_clash import ContextFailurePolicyContentClash
from src.llm.context.context_failure.context_failure_policy.context_failure_policy_content_confusion.context_failure_policy_content_confusion import ContextFailurePolicyContentConfusion
from src.llm.context.context_failure.context_failure_policy.context_failure_policy_content_poisoning.context_failure_policy_content_poisoning import ContextFailurePolicyContentPoisoning
from src.llm.context.context_failure.context_failure_policy.context_failure_policy_content_distraction.context_failure_policy_content_distraction import ContextFailurePolicyContentDistraction


class ContextConfig(BaseModel):
    """Settings that decide how a context reacts to the failures it can run into.
    Each kind of failure has its own field that holds the policy used to handle it.
    A policy describes what happens to the context once the failure is detected, for example removing or rewriting messages.
    Leaving a field empty means that failure is not handled and the context stays as it is.
    Swapping one policy for another makes it easy to compare strategies against the same conversation."""

    model_config = ConfigDict(arbitrary_types_allowed = True)

    content_clash_policy: Optional[ContextFailurePolicyContentClash] = Field(
        description = "Policy for content clash, when parts of the context contradict each other. None means the clash is left as it is.",
        default = None
    )
    content_confusion_policy: Optional[ContextFailurePolicyContentConfusion] = Field(
        description = "Policy for content confusion, when irrelevant content leads the model to a worse answer. None means it is left as it is.",
        default = None
    )
    content_poisoning_policy: Optional[ContextFailurePolicyContentPoisoning] = Field(
        description = "Policy for content poisoning, when a hallucination or an error gets into the context and is repeated later. None means it is left as it is.",
        default = None
    )
    content_distraction_policy: Optional[ContextFailurePolicyContentDistraction] = Field(
        description = "Policy for content distraction, when the context grows so long that the model focuses on it instead of the task. None means it is left as it is.",
        default = None
    )
