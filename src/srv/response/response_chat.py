from typing import Literal
from pydantic import BaseModel, Field


class ResponseChat(BaseModel):
    """One event of the reply of an agent to a chat message, sent to the browser as a line of JSON.
    A text event carries the next piece of the reply while the model is still writing it.
    The reply event comes last and carries the whole answer, which replaces the streamed pieces.
    An error event replaces the reply when the agent fails after the stream has started.
    A model that cannot stream sends no text events, so the browser simply waits for the reply."""

    type: Literal["text", "reply", "error"] = Field(
        description = "Kind of the event, text for a streamed piece, reply for the whole answer, error for a failure."
    )
    text: str = Field(
        description = "The streamed piece, the whole answer or the description of the error."
    )
