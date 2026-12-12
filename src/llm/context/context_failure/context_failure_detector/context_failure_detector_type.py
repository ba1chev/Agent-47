from enum import Enum


class ContextFailureDetectorType(Enum):
    """Identifies each detector that can find a failure in a context.
    For now there is one detector per failure, so the members mirror ContextFailureType.
    The detector factory uses it to decide which detector class to build.
    Alternative detectors for the same failure can be added later as new members.
    The values are plain strings, so they read well in logs and saved settings."""

    CONTENT_POISONING = "content_poisoning"
    CONTENT_DISTRACTION = "content_distraction"
