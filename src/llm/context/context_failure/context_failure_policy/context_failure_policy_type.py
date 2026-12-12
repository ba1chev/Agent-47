from enum import Enum


class ContextFailurePolicyType(Enum):
    """Identifies each policy that can handle a context failure.
    For now there is one policy per failure, so the members mirror ContextFailureType.
    The policy factory uses it to decide which policy class to build.
    Alternative policies for the same failure can be added later as new members.
    The values are plain strings, so they read well in logs and saved settings."""

    CONTENT_CLASH = "content_clash"
    CONTENT_CONFUSION = "content_confusion"
    CONTENT_POISONING = "content_poisoning"
    CONTENT_DISTRACTION = "content_distraction"
