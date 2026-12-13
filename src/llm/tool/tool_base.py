from pydantic import BaseModel
from abc import ABC, abstractmethod
from typing import Generic, TypeVar

from src.llm.tool.tool_type import ToolType
from src.llm.trace.trace_type import TraceType
from src.llm.trace.trace_tool.trace_tool import TraceTool
from src.llm.trace.trace_factory.trace_factory import TraceFactory

TToolInput = TypeVar("TToolInput", bound = BaseModel)
TToolOutput = TypeVar("TToolOutput")


class ToolBase(ABC, Generic[
    TToolInput, TToolOutput
]):
    """Common base for every tool that a model can call through an agent.
    A tool describes itself with its type, a description and the pydantic model of its input, from which the JSON schema for the model is built.
    The arguments chosen by the model are validated against that input model before execute is called.
    Execute only does the work and returns its result, turning the result or an error into a tool message is the job of the agent.
    The output type is generic, so a tool can return plain text or a structured result.
    Every tool has its own trace, which records its creation and what it executes and is returned by get_trace."""

    def __init__(self) -> None:
        self._trace: TraceTool = TraceFactory().create(TraceType.TRACE_TOOL)
        self._trace.start(f"Creating the tool {self.get_type().value}")
        self._trace.end("The tool is ready")

    def get_trace(self) -> TraceTool:
        return self._trace

    @abstractmethod
    def get_type(self) -> ToolType:
        raise NotImplementedError("Must be implemented")

    @abstractmethod
    def get_description(self) -> str:
        raise NotImplementedError("Must be implemented")

    @abstractmethod
    def get_input_type(self) -> type[TToolInput]:
        raise NotImplementedError("Must be implemented")

    @abstractmethod
    def execute(self, input: TToolInput) -> TToolOutput:
        raise NotImplementedError("Must be implemented")

    @abstractmethod
    def clone(self) -> ToolBase:
        raise NotImplementedError("Must be implemented")
