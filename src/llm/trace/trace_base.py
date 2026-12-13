from uuid import uuid4
from pathlib import Path
from sys import _getframe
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
    Its interface is as small as logging, start opens a step with a message that says what is happening, end closes the last open step with a message that says how it went and fail closes it with an error.
    All three take any keyword data, which is turned into plain data at once, and every step finds out by itself which class and method started it and which of our functions led there.
    The open steps are shared through a context variable, so the steps of different traces nest into one tree, and closing a step also closes the steps still open inside it.
    Steps left open by a call that failed are closed as interrupted when the trace starts a new step, and using start with with records the exception that left the step.
    Subclasses only say which trace they are through get_type and implement clone."""

    _source: ClassVar[Path] = Path(__file__).resolve().parents[2]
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

    def start(self, message: str, /, **data: Any) -> AbstractContextManager[None]:
        self._interrupt(message)
        stack = self._open.get()
        frame = _getframe(1)
        owner = frame.f_locals.get("self")
        span = TraceSpan(
            parent_id = stack[-1].id if stack else None, trace_id = self._id, trace_type = self.get_type(),
            class_name = type(owner).__name__ if owner is not None else None, method = frame.f_code.co_qualname,
            callers = self._callers(frame.f_back), start_message = message, input = self._dump(data)
        )
        self._spans.append(span)
        self._open.set((*stack, span))
        return self._guard(span)

    def end(self, message: Optional[str] = None, /, **data: Any) -> None:
        span = self._last()
        if span is not None:
            span.end_message = message
            span.output = self._dump(data)
            self._close(span, TraceSpanStatus.OK)

    def fail(self, error: BaseException, /, **data: Any) -> None:
        span = self._last()
        if span is not None:
            span.output = self._dump(data)
            self._close(span, TraceSpanStatus.ERROR, f"{type(error).__name__}: {error}")

    @abstractmethod
    def clone(self) -> TraceBase:
        raise NotImplementedError("Must be implemented")

    def _last(self) -> Optional[TraceSpan]:
        return next((span for span in reversed(self._spans) if span.status is TraceSpanStatus.RUNNING), None)

    def _interrupt(self, message: str) -> None:
        stack = self._open.get()
        for span in self._spans:
            if span.status is TraceSpanStatus.RUNNING and all(span is not other for other in stack):
                self._finish(span, TraceSpanStatus.ERROR, "Interrupted, the step was left open by a call that failed.")
        repeated = next((span for span in self._spans if span.status is TraceSpanStatus.RUNNING and span.start_message == message), None)
        if repeated is not None:
            self._close(repeated, TraceSpanStatus.ERROR, "Interrupted, the step started again before it was ended.")

    def _close(self, span: TraceSpan, status: TraceSpanStatus, error: Optional[str] = None) -> None:
        stack = self._open.get()
        index = next((index for index, other in enumerate(stack) if other is span), len(stack))
        position = next(position for position, other in enumerate(self._spans) if other is span)
        self._open.set(stack[:index])
        for other in [*stack[index:], *self._spans[position:]]:
            if other.status is TraceSpanStatus.RUNNING:
                self._finish(other, status, error)

    @staticmethod
    def _finish(span: TraceSpan, status: TraceSpanStatus, error: Optional[str]) -> None:
        span.status = status
        span.error = error
        span.finished_at = datetime.now(timezone.utc)
        span.duration_ms = (span.finished_at - span.started_at).total_seconds() * 1000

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

    @classmethod
    def _callers(cls, frame: Any) -> list[str]:
        callers = list()
        while frame is not None:
            path = Path(frame.f_code.co_filename)
            name = frame.f_code.co_qualname
            if path.is_relative_to(cls._source) and not path.is_relative_to(cls._source / "llm" / "trace") and "<" not in name:
                callers.append(name)
            frame = frame.f_back
        return callers[::-1]

    @staticmethod
    def _dump(data: dict[str, Any]) -> dict[str, Any]:
        return to_jsonable_python(data, fallback = TraceBase._describe)

    @staticmethod
    def _describe(value: Any) -> Any:
        return value.get_type().value if hasattr(value, "get_type") else type(value).__name__
