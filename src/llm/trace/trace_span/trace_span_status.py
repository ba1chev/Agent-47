from enum import Enum


class TraceSpanStatus(Enum):
    """The state of a span during its lifetime.
    A span is running from the call to start until the step is ended.
    It becomes ok when end is called, or when the step around it ends while it is still open.
    It becomes error when an exception leaves a start used with with, or when the same step starts again before it was ended.
    The values are plain strings, so they read well in logs and in the user interface."""

    RUNNING = "running"
    OK = "ok"
    ERROR = "error"
