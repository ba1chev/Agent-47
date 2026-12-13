from src.llm.trace.trace_type import TraceType
from src.llm.trace.trace_base import TraceBase


class TraceMessage(TraceBase):
    """The trace that follows one message of a conversation.
    It adds nothing to the interface of the base, the message simply calls start and end when it is created.
    The callers of that step show which class made the message, for example a model for a reply, an agent for a tool result or the message factory for a message loaded from memory.
    The trace is kept outside the fields of the message, so it never ends up in its JSON or in the long term memory.
    It is built by the trace factory from TraceType.TRACE_MESSAGE, and every message creates its own."""

    def get_type(self) -> TraceType:
        return TraceType.TRACE_MESSAGE

    def clone(self) -> TraceMessage:
        return TraceMessage()
