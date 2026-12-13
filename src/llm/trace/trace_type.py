from enum import Enum


class TraceType(Enum):
    """Identifies each trace that can follow one part of the sandbox.
    Every hierarchy of the project, such as agents, models or tools, gets its own trace class and a member here.
    The trace factory uses it to decide which trace class to build.
    Every span keeps the member of the trace that recorded it, so the spans of one hierarchy can be filtered.
    The values are plain strings, so they read well in logs and in the user interface."""

    TRACE_AGENT = "agent"
    TRACE_MODEL = "model"
    TRACE_TOOL = "tool"
    TRACE_CONTEXT = "context"
    TRACE_MEMORY = "memory"
    TRACE_MESSAGE = "message"
