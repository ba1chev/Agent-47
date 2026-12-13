from uuid import uuid4
from contextvars import ContextVar
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pydantic_core import to_jsonable_python
from typing import Any, ClassVar, Iterator, Optional
from contextlib import AbstractContextManager, contextmanager

from src.llm.trace.trace_type import TraceType
from src.llm.trace.trace_span.trace_span import TraceSpan
from src.llm.trace.trace_span.trace_span_status import TraceSpanStatus


class TraceBase(ABC):
    """Common base for every trace, the recorder that follows one object of a hierarchy, such as one agent.
    Its interface is as small as logging, start opens a step under a name, end closes the last open step with that name and fail closes it with an error.
    Both take any keyword data, which is turned into plain data at once, objects of the sandbox by their type and unknown objects by their class name.
    The open steps are shared through a context variable, so the steps of different traces nest into one tree, and ending a step also ends the steps still open inside it.
    A step that starts again before it was ended is closed as interrupted, and using start with with records the exception that left the step.
    Subclasses only say which trace they are through get_type and implement clone."""

    _open: ClassVar[ContextVar[tuple[TraceSpan, ...]]] = ContextVar("trace_open_spans", default = tuple())

    def __init__(self) -> None:
        self._id: str = str(uuid4())
        self._spans: list[TraceSpan] = list()

    @abstractmethod
    def get_type(self) -> TraceType:
        raise NotImplementedError("Must be implemented")

    def get_id(self) -> str:
        return self._id

    def get_spans(self) -> list[TraceSpan]:
        return [span.clone() for span in self._spans]

    def start(self, name: str, /, **data: Any) -> AbstractContextManager[None]:
        stale = self._find(name)
        if stale is not None:
            self._close(stale, TraceSpanStatus.ERROR, "Interrupted, the step started again before it was ended.")
        stack = self._open.get()
        span = TraceSpan(
            parent_id = stack[-1].id if stack else None, trace_id = self._id, trace_type = self.get_type(),
            name = name, input = self._dump(data)
        )
        self._spans.append(span)
        self._open.set((*stack, span))
        return self._guard(span)

    def end(self, name: str, /, **data: Any) -> None:
        span = self._find(name)
        if span is not None:
            span.output = self._dump(data)
            self._close(span, TraceSpanStatus.OK)

    def fail(self, name: str, error: BaseException, /, **data: Any) -> None:
        span = self._find(name)
        if span is not None:
            span.output = self._dump(data)
            self._close(span, TraceSpanStatus.ERROR, f"{type(error).__name__}: {error}")

    @abstractmethod
    def clone(self) -> TraceBase:
        raise NotImplementedError("Must be implemented")

    def _find(self, name: str) -> Optional[TraceSpan]:
        return next((span for span in reversed(self._spans) if span.name == name and span.status is TraceSpanStatus.RUNNING), None)

    def _close(self, span: TraceSpan, status: TraceSpanStatus, error: Optional[str] = None) -> None:
        stack = self._open.get()
        index = next((index for index, other in enumerate(stack) if other is span), len(stack))
        position = next(position for position, other in enumerate(self._spans) if other is span)
        self._open.set(stack[:index])
        for other in [*stack[index:], *self._spans[position:]]:
            if other.status is TraceSpanStatus.RUNNING:
                other.status = status
                other.error = error
                other.finished_at = datetime.now(timezone.utc)
                other.duration_ms = (other.finished_at - other.started_at).total_seconds() * 1000

    @contextmanager
    def _guard(self, span: TraceSpan) -> Iterator[None]:
        try:
            yield
        except BaseException as error:
            if span.status is TraceSpanStatus.RUNNING:
                self._close(span, TraceSpanStatus.ERROR, f"{type(error).__name__}: {error}")
            raise
        if span.status is TraceSpanStatus.RUNNING:
            self._close(span, TraceSpanStatus.OK)

    @staticmethod
    def _dump(data: dict[str, Any]) -> dict[str, Any]:
        return to_jsonable_python(data, fallback = TraceBase._describe)

    @staticmethod
    def _describe(value: Any) -> Any:
        return value.get_type().value if hasattr(value, "get_type") else type(value).__name__
