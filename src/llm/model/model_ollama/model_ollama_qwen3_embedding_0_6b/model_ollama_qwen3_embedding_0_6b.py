from typing import Callable, Optional
from langchain_ollama import OllamaEmbeddings

from src.llm.tool.tool_base import ToolBase
from src.llm.model.model_base import ModelBase
from src.llm.model.model_ollama.model_ollama_type import ModelTypeOllama
from src.llm.model.model_ollama.model_ollama_qwen3_embedding_0_6b.model_ollama_qwen3_embedding_0_6b_config import ModelOllamaQwen3Embedding0_6BConfig


class ModelOllamaQwen3Embedding0_6B(ModelBase[str, list[float]]):
    """The qwen3-embedding:0.6b model running on a local Ollama server.
    It turns text into a vector of numbers instead of generating a reply.
    Texts with a similar meaning get vectors that are close to each other, which makes it useful for search and retrieval.
    Each call embeds a single text and returns its vector, so there is no text to stream and on_text is ignored.
    The length of the vector can be reduced through its config to save storage."""

    def __init__(self, config: ModelOllamaQwen3Embedding0_6BConfig) -> None:
        super().__init__(config)

    def get_type(self) -> ModelTypeOllama:
        return ModelTypeOllama.MODEL_QWEN_3_EMBEDDING_0_6B

    def invoke(self, input: str, tools: Optional[list[ToolBase]] = None,
            on_text: Optional[Callable[[str], None]] = None) -> list[float]:
        self._trace.start(f"Embedding {len(input)} characters with {self.get_type().value}", model = self.get_type(), text = input, config = self._config)
        output = OllamaEmbeddings(
            model = self.get_type().value,
            num_ctx = self._config.max_input_tokens,
            dimensions = self._config.dimensions
        ).embed_query(input)
        self._trace.end(f"Embedded the text into {len(output)} dimensions")
        return output

    def clone(self) -> ModelOllamaQwen3Embedding0_6B:
        return ModelOllamaQwen3Embedding0_6B(self._config.model_copy(deep = True))
