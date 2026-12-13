from src.llm.trace.trace_type import TraceType
from src.llm.trace.trace_base import TraceBase


class TraceModel(TraceBase):
    """The trace that follows one model through every call it makes.
    It adds nothing to the interface of the base, the model simply calls start and end around each invoke.
    Every call records the exact messages, the offered tools and the config the model used, and the whole reply with its thinking and usage.
    A call made by an agent nests under the step of the agent that was open at that moment, so the conversation behind every round can be read.
    It is built by the trace factory from TraceType.TRACE_MODEL, and every model creates its own."""

    def get_type(self) -> TraceType:
        return TraceType.TRACE_MODEL

    def clone(self) -> TraceModel:
        return TraceModel()
