from src.llm.trace.trace_type import TraceType
from src.llm.trace.trace_base import TraceBase


class TraceTool(TraceBase):
    """The trace that follows one tool through everything it executes.
    It adds nothing to the interface of the base, the tool simply calls start and end around its own work.
    Every execution records the validated input it received and the output it returned, and slow preparations such as starting a sandbox can be steps of their own.
    An execution requested by an agent nests under the tool step of the agent, so a failed tool shows exactly which of its steps failed.
    It is built by the trace factory from TraceType.TRACE_TOOL, and every tool creates its own."""

    def get_type(self) -> TraceType:
        return TraceType.TRACE_TOOL

    def clone(self) -> TraceTool:
        return TraceTool()
