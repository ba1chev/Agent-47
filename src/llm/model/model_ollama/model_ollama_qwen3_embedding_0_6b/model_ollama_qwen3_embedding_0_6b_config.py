from pydantic import Field
from typing import Optional

from src.llm.model.model_config import ModelConfig


class ModelOllamaQwen3Embedding0_6BConfig(ModelConfig):
    """Settings for the qwen3-embedding:0.6b model running on Ollama.
    An embedding model does not generate text, so it has no sampling or output length settings.
    It only controls how much text it reads at once and how long the resulting vector is.
    Setting a field to None leaves the decision to Ollama and the model's own defaults.
    The values are validated when the config is created, so invalid settings fail early."""

    max_input_tokens: Optional[int] = Field(
        description = (
            "Size of the context window, sent to Ollama as num_ctx. Text longer than this is truncated before it is "
            "embedded. The model supports up to 32768, but larger windows use more memory."
        ),
        default = 8192,
        gt = 0,
        le = 32768
    )
    dimensions: Optional[int] = Field(
        description = (
            "Length of the returned vector. The model produces 1024 values and can shorten them with little loss "
            "in quality, which saves storage and speeds up similarity search."
        ),
        default = 1024,
        ge = 32,
        le = 1024
    )
