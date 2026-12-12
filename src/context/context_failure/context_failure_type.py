from enum import Enum


class ContextFailureType(Enum):
    """Identifies each kind of failure a context can run into.
    Every concrete failure class has a matching member here.
    The failure factory uses it to decide which failure class to build.
    The values are plain strings, so they read well in logs and saved settings.
    Supporting a new kind of failure starts with adding a member here."""

    CONTENT_CLASH = "content_clash"
    CONTENT_CONFUSION = "content_confusion"
    CONTENT_POISONING = "content_poisoning"
    CONTENT_DISTRACTION = "content_distraction"
