from src.llm.trace.trace_type import TraceType
from src.llm.trace.trace_base import TraceBase


class TraceContext(TraceBase):
    """The trace that follows one object of the context hierarchy, such as the context, its window, a detector or an operation.
    It adds nothing to the interface of the base, the object simply calls start and end around its own work.
    The context records every message added to the history and every time the policies run, and the window records which messages fit into its tokens.
    Detectors record the failures they find and operations record the messages they remove, so it is clear why the history changed.
    It is built by the trace factory from TraceType.TRACE_CONTEXT, and every object of the hierarchy creates its own."""

    def get_type(self) -> TraceType:
        return TraceType.TRACE_CONTEXT

    def clone(self) -> TraceContext:
        return TraceContext()
