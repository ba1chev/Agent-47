from pydantic import Field
from typing import Optional

from src.llm.model.model_config import ModelConfig


class ModelOllamaQwen3VL8BThinkingConfig(ModelConfig):
    """Generation settings for the qwen3-vl:8b-thinking model running on Ollama.
    The sampling defaults match the parameters that ship with the model in Ollama.
    The context and output limits are kept well below the model maximum so it runs comfortably on a laptop.
    Setting a field to None leaves the decision to Ollama and the model's own defaults.
    The values are validated when the config is created, so invalid settings fail early."""

    temperature: Optional[float] = Field(
        description = (
            "Controls randomness. 0 is near-deterministic and best for extraction, classification and tool calling; "
            "1.0 is the default Qwen recommends for this model; higher values get creative but less coherent."
        ),
        default = 1.0,
        ge = 0.0,
        le = 2.0
    )
    top_p: Optional[float] = Field(
        description = (
            "Nucleus sampling: the model samples only from the smallest set of tokens whose cumulative "
            "probability reaches top_p. Lower values make output more focused, 1.0 disables the cutoff."
        ),
        default = 0.95,
        gt = 0.0,
        le = 1.0
    )
    top_k: Optional[int] = Field(
        description = (
            "Limits sampling to the k most likely next tokens. Lower values are more conservative, "
            "higher values allow more variety."
        ),
        default = 20,
        ge = 1
    )
    max_output_tokens: Optional[int] = Field(
        description = (
            "Upper bound on the number of tokens generated in one response, sent to Ollama as num_predict. "
            "The model thinks before it answers and the thinking counts towards this limit, so keep it generous."
        ),
        default = 8192,
        gt = 0
    )
    max_input_tokens: Optional[int] = Field(
        description = (
            "Size of the context window, sent to Ollama as num_ctx. It must hold the prompt, the history and the "
            "generated tokens. The model supports up to 262144, but larger windows use more memory."
        ),
        default = 32768,
        gt = 0,
        le = 262144
    )
