from src.llm.trace.trace_type import TraceType
from src.llm.trace.trace_base import TraceBase


class TraceAgent(TraceBase):
    """The trace that follows one agent through its whole life.
    It adds nothing to the interface of the base, the agent simply calls start and end around the steps it wants to record.
    The agent records its creation, every turn, every round of a turn and every tool call, together with the messages, tools and config involved.
    Traces of other hierarchies, such as models or tools, nest their steps under the step of the agent that is open at that moment.
    It is built by the trace factory from TraceType.TRACE_AGENT, and every agent creates its own."""

    def get_type(self) -> TraceType:
        return TraceType.TRACE_AGENT

    def clone(self) -> TraceAgent:
        return TraceAgent()
