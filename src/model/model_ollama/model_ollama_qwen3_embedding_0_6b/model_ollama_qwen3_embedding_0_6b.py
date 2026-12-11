from langchain_ollama import OllamaEmbeddings

from src.model.model_ollama.model_ollama_base import ModelOllamaBase
from src.model.model_ollama.model_ollama_type import ModelTypeOllama
from src.model.model_ollama.model_ollama_qwen3_embedding_0_6b.model_ollama_qwen3_embedding_0_6b_config import ModelOllamaQwen3Embedding0_6BConfig


class ModelOllamaQwen3Embedding0_6B(ModelOllamaBase[str, list[float]]):
    """The qwen3-embedding:0.6b model running on a local Ollama server.
    It turns text into a vector of numbers instead of generating a reply.
    Texts with a similar meaning get vectors that are close to each other, which makes it useful for search and retrieval.
    Each call embeds a single text and returns its vector.
    The length of the vector can be reduced through its config to save storage."""

    def __init__(self, config: ModelOllamaQwen3Embedding0_6BConfig) -> None:
        super().__init__(config)

    def invoke(self, input: str) -> list[float]:
        return OllamaEmbeddings(
            model = ModelTypeOllama.MODEL_QWEN_3_EMBEDDING_0_6B.value,
            num_ctx = self._config.max_input_tokens,
            dimensions = self._config.dimensions
        ).embed_query(input)
