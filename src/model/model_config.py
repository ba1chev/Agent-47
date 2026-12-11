from typing import Optional
from pydantic import BaseModel, Field


class ModelConfig(BaseModel):
    """Generation settings that are shared across all model providers.
    Each field controls one aspect of how the model samples and how much text it reads and writes.
    The defaults are a balanced starting point for chat and can be tuned per experiment.
    Setting a field to None means the provider's own default is used instead.
    Providers that do not support a given setting are expected to ignore it."""

    top_p: Optional[float] = Field(
        description = (
            "Nucleus sampling: the model samples only from the smallest set of tokens whose cumulative "
            "probability reaches top_p. Lower values (e.g. 0.5) make output more focused, 1.0 disables the cutoff. "
            "Usually tune either this or temperature, not both."
        ),
        default = 0.9,
        gt = 0.0,
        le = 1.0
    )
    top_k: Optional[int] = Field(
        description = (
            "Limits sampling to the k most likely next tokens. Lower values (e.g. 10) are more conservative, "
            "higher values (e.g. 100) allow more variety. Not supported by every provider."
        ),
        default = 40,
        ge = 1
    )
    temperature: Optional[float] = Field(
        description = (
            "Controls randomness. 0 is near-deterministic and best for extraction, classification and tool calling; "
            "around 0.7 is balanced for chat; above 1.0 gets creative but less coherent."
        ),
        default = 0.7,
        ge = 0.0,
        le = 2.0
    )
    prompt_caching: Optional[bool] = Field(
        description = (
            "Reuse the processed prefix of the prompt (system prompt, tools, earlier turns) across requests "
            "to cut latency and input cost. Pays off when long prefixes repeat between calls."
        ),
        default = True
    )
    max_output_tokens: Optional[int] = Field(
        description = (
            "Upper bound on the number of tokens the model may generate in one response. Generation stops "
            "(and the response is truncated) when it is reached. Reasoning models spend part of it on thinking."
        ),
        default = 2048,
        gt = 0
    )
    max_input_tokens: Optional[int] = Field(
        description = (
            "Size of the context window to use for the input: prompt, history and tool results. Content beyond it "
            "is truncated or rejected depending on the provider. Larger windows use more memory on local models."
        ),
        default = 8192,
        gt = 0
    )
