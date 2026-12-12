from pydantic import BaseModel, Field


class ResponseChat(BaseModel):
    """The reply of an agent to one chat message.
    It carries only the text, which is all the chat form needs to show.
    Errors are not returned here but as an HTTP error with a description.
    More fields such as usage can be added when the models start to fill them.
    It is serialized to JSON by FastAPI."""

    reply: str = Field(
        description = "Text the agent answered."
    )
