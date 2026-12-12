from typing import Optional
from pydantic import BaseModel, ConfigDict, Field

from src.llm.context.context_failure.context_failure_policy.context_failure_policy_content_clash.context_failure_policy_content_clash import ContextFailurePolicyContentClash
from src.llm.context.context_failure.context_failure_policy.context_failure_policy_content_confusion.context_failure_policy_content_confusion import ContextFailurePolicyContentConfusion
from src.llm.context.context_failure.context_failure_policy.context_failure_policy_content_poisoning.context_failure_policy_content_poisoning import ContextFailurePolicyContentPoisoning
from src.llm.context.context_failure.context_failure_policy.context_failure_policy_content_distraction.context_failure_policy_content_distraction import ContextFailurePolicyContentDistraction
from src.llm.context.context_failure.context_failure_detector.context_failure_detector_content_poisoning.context_failure_detector_content_poisoning import ContextFailureDetectorContentPoisoning
from src.llm.context.context_failure.context_failure_detector.context_failure_detector_content_distraction.context_failure_detector_content_distraction import ContextFailureDetectorContentDistraction


class ContextConfig(BaseModel):
    """Settings that decide how a context finds and handles the failures it can run into.
    A detector field says how a failure is found, and a policy field says what happens once it is found.
    A policy describes how the context changes, for example by removing or trimming messages.
    Leaving a field empty means that failure is not looked for or not handled, and the context stays as it is.
    Swapping one detector or policy for another makes it easy to compare strategies against the same conversation."""

    model_config = ConfigDict(arbitrary_types_allowed = True)

    content_clash_policy: Optional[ContextFailurePolicyContentClash] = Field(
        description = "Policy for content clash, when parts of the context contradict each other. None means the clash is left as it is.",
        default = None
    )
    content_confusion_policy: Optional[ContextFailurePolicyContentConfusion] = Field(
        description = "Policy for content confusion, when irrelevant content leads the model to a worse answer. None means it is left as it is.",
        default = None
    )
    content_poisoning_detector: Optional[ContextFailureDetectorContentPoisoning] = Field(
        description = "Detector for content poisoning, it reports failed tool calls the AI has moved on from and AI messages that repeat in a loop. None means poisoning is not looked for.",
        default = None
    )
    content_poisoning_policy: Optional[ContextFailurePolicyContentPoisoning] = Field(
        description = "Policy for content poisoning, when a hallucination or an error gets into the context and is repeated later. None means it is left as it is.",
        default = None
    )
    content_distraction_detector: Optional[ContextFailureDetectorContentDistraction] = Field(
        description = "Detector for content distraction, it reports the failure when the context grows past its token limit. None means distraction is not looked for.",
        default = None
    )
    content_distraction_policy: Optional[ContextFailurePolicyContentDistraction] = Field(
        description = "Policy for content distraction, when the context grows so long that the model focuses on it instead of the task. None means it is left as it is.",
        default = None
    )
