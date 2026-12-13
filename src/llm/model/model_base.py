from abc import ABC, abstractmethod
from typing import Callable, Generic, TypeVar, Optional

from src.llm.tool.tool_base import ToolBase
from src.llm.trace.trace_type import TraceType
from src.llm.model.model_type import ModelType
from src.llm.model.model_config import ModelConfig
from src.llm.trace.trace_model.trace_model import TraceModel
from src.llm.trace.trace_factory.trace_factory import TraceFactory

TModelInput = TypeVar("TModelInput")
TModelOutput = TypeVar("TModelOutput")


class ModelBase(ABC, Generic[
    TModelInput, TModelOutput
]):
    """Common interface for every language model provider, which hides the details of a specific SDK behind a single invoke method.
    Agents depend on this interface, so a provider can be swapped without changing agent logic.
    Input and output types are generic, so chat models take a conversation while embedding models take plain text.
    The tools passed to invoke are offered to the model and on_text receives every piece of text as it arrives, while models that cannot call tools or stream ignore them.
    Every model has its own trace, which records its creation and each call and is returned by get_trace.
    Subclasses say which model they are through get_type and implement invoke and clone."""

    def __init__(self, config: ModelConfig) -> None:
        self._config: ModelConfig = config
        self._trace: TraceModel = TraceFactory().create(TraceType.TRACE_MODEL)
        self._trace.start(f"Creating the model {self.get_type().value}", config = config)
        self._trace.end("The model is ready")

    def get_trace(self) -> TraceModel:
        return self._trace

    @abstractmethod
    def get_type(self) -> ModelType:
        raise NotImplementedError("Must be implemented")

    @abstractmethod
    def invoke(self, input: TModelInput, tools: Optional[list[ToolBase]] = None,
            on_text: Optional[Callable[[str], None]] = None) -> TModelOutput:
        raise NotImplementedError("Must be implemented")

    @abstractmethod
    def clone(self) -> ModelBase:
        raise NotImplementedError("Must be implemented")
