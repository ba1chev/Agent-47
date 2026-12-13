from src.llm.trace.trace_base import TraceBase
from src.llm.trace.trace_span.trace_span import TraceSpan


class TraceManager:
    """Entry point for reading the traces of the sandbox together.
    It asks every trace it receives for its spans and merges them into a single list.
    The list is ordered by start time, and every span keeps the id of its parent, so a user interface can build the tree.
    Running spans are included, so calling it again while an agent works shows the progress as it happens.
    It never changes the traces, because every trace returns copies of its spans."""

    @staticmethod
    def manage(traces: list[TraceBase]) -> list[TraceSpan]:
        return sorted([span for trace in traces for span in trace.get_spans()], key = lambda span: span.started_at)
