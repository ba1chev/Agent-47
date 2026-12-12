from typing import Any
from pydantic import BaseModel, Field


class MessageAIToolCall(BaseModel):
    """A request from the AI to run one tool with specific arguments.
    The AI decides which tool to call and fills in the arguments, but the agent runs it.
    The result goes back to the AI as a tool message with the same id.
    The arguments are already parsed into a dictionary, whatever format the provider used.
    One AI message can contain several tool calls that can run in parallel."""

    id: str = Field(
        description = "Identifier given by the provider. The matching tool message must repeat it."
    )
    name: str = Field(
        description = "Name of the tool to run, as it was declared to the model."
    )
    arguments: dict[str, Any] = Field(
        description = "Arguments for the tool, parsed from the JSON the model produced.",
        default_factory = dict
    )
