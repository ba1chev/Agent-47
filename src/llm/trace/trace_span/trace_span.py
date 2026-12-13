from uuid import uuid4
from typing import Any, Optional
from pydantic import BaseModel, Field
from datetime import datetime, timezone

from src.llm.trace.trace_type import TraceType
from src.llm.trace.trace_span.trace_span_status import TraceSpanStatus


class TraceSpan(BaseModel):
    """One step recorded by a trace, from the moment it starts until it ends.
    It keeps the message and the data given to start and to end, as plain data that can be sent to a user interface as JSON.
    Its parent is the step that was open when it started, even when that step belongs to the trace of another hierarchy.
    Following the parents turns the spans of all traces into one tree, for example a model call inside the turn of an agent.
    It also knows which class and method of the sandbox started it and which of our functions called that method, so factories and managers show up as well.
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
    class_name: Optional[str] = Field(
        description = "Class of the object whose method started the step, for example ModelOllamaQwen3_5_4B. None for a static method or a function.",
        default = None
    )
    method: str = Field(
        description = "Qualified name of the method that started the step, with the class that defines it, for example ModelOllamaBase.invoke.",
        default = ""
    )
    callers: list[str] = Field(
        description = "Our functions and methods that led to that method, the outermost first, for example chat, AgentCode.invoke.",
        default_factory = list
    )
    start_message: str = Field(
        description = "Message given to start, which says what the step does, for example Running the command: ls."
    )
    end_message: Optional[str] = Field(
        description = "Message given to end, which says how the step went. None while it is running, when it failed or when end got no message.",
        default = None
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
