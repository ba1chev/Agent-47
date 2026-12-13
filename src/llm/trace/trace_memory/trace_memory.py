from src.llm.trace.trace_type import TraceType
from src.llm.trace.trace_base import TraceBase


class TraceMemory(TraceBase):
    """The trace that follows one memory of an agent, short term or long term.
    It adds nothing to the interface of the base, the memory simply calls start and end around its own work.
    A short term memory records every time the agent recalls the messages it sends to the model.
    A long term memory records the database it opens and every message it saves or loads.
    It is built by the trace factory from TraceType.TRACE_MEMORY, and every memory creates its own."""

    def get_type(self) -> TraceType:
        return TraceType.TRACE_MEMORY

    def clone(self) -> TraceMemory:
        return TraceMemory()
