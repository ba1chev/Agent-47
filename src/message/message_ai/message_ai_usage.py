from typing import Optional
from pydantic import BaseModel, Field


class MessageAIUsage(BaseModel):
    """How many tokens and how much time one AI response cost.
    It makes it possible to compare strategies and models by cost and speed, not only by quality.
    Cached tokens are counted separately because they are much cheaper than regular input tokens.
    Providers that do not report a value leave it at zero.
    Latency is measured by the model class around the whole call."""

    input_tokens: int = Field(
        description = "Input tokens that were processed without cache.",
        default = 0
    )
    output_tokens: int = Field(
        description = "Generated tokens, thinking included.",
        default = 0
    )
    cache_read_tokens: int = Field(
        description = "Input tokens that were read from the prompt cache.",
        default = 0
    )
    cache_write_tokens: int = Field(
        description = "Input tokens that were written to the prompt cache.",
        default = 0
    )
    latency_ms: Optional[int] = Field(
        description = "Time from sending the request to receiving the full response, in milliseconds.",
        default = None
    )
