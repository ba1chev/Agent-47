from uuid import uuid4
from typing import Any, Optional
from pydantic import BaseModel, Field
from datetime import datetime, timezone

from src.llm.trace.trace_type import TraceType
from src.llm.trace.trace_span.trace_span_status import TraceSpanStatus


class TraceSpan(BaseModel):
    """One step recorded by a trace, from the moment it starts until it ends.
    It keeps the data given to start as its input and the data given to end as its output, as plain data that can be sent to a user interface as JSON.
    Its parent is the step that was open when it started, even when that step belongs to the trace of another hierarchy.
    Following the parents turns the spans of all traces into one tree, for example a model call inside the turn of an agent.
    A span is stored as soon as it starts, so the steps that are still running can be shown before they end."""

    id: str = Field(
        description = "Unique identifier of the span, generated automatically.",
        default_factory = lambda: str(uuid4())
    )
    parent_id: Optional[str] = Field(
        description = "Id of the span that was open when this one started. None for a span at the top of the tree.",
        default = None
    )
    trace_id: str = Field(
        description = "Id of the trace that recorded the span."
    )
    trace_type: TraceType = Field(
        description = "Kind of the trace that recorded the span."
    )
    name: str = Field(
        description = "Name of the step as given to start, for example invoke or tool."
    )
    status: TraceSpanStatus = Field(
        description = "Whether the step is still running, has ended or has failed.",
        default = TraceSpanStatus.RUNNING
    )
    started_at: datetime = Field(
        description = "Time the step started, in UTC.",
        default_factory = lambda: datetime.now(timezone.utc)
    )
    finished_at: Optional[datetime] = Field(
        description = "Time the step ended, in UTC. None while it is running.",
        default = None
    )
    duration_ms: Optional[float] = Field(
        description = "How long the step took, in milliseconds. None while it is running.",
        default = None
    )
    input: dict[str, Any] = Field(
        description = "Data given to start, as plain data.",
        default_factory = dict
    )
    output: dict[str, Any] = Field(
        description = "Data given to end, as plain data. Empty while the step is running or when it failed.",
        default_factory = dict
    )
    error: Optional[str] = Field(
        description = "Why the step failed, the exception or the interruption. None when it did not fail.",
        default = None
    )

    def clone(self) -> TraceSpan:
        return self.model_copy(deep = True)
