from abc import ABC, abstractmethod
from typing import Callable, Generic, TypeVar, Optional

from pydantic import BaseModel

from src.llm.tool.tool_base import ToolBase
from src.llm.context.context import Context
from src.llm.trace.trace_type import TraceType
from src.llm.trace.trace_base import TraceBase
from src.llm.model.model_base import ModelBase
from src.llm.agent.agent_config import AgentConfig
from src.llm.context.context_window import ContextWindow
from src.llm.message.message_ai.message_ai import MessageAI
from src.llm.trace.trace_agent.trace_agent import TraceAgent
from src.llm.message.message_tool.message_tool import MessageTool
from src.llm.trace.trace_factory.trace_factory import TraceFactory
from src.llm.memory.memory_factory.memory_factory import MemoryFactory
from src.llm.message.message_system.message_system import MessageSystem
from src.llm.memory.memory_long_term.memory_long_term_type import MemoryTypeLongTerm
from src.llm.memory.memory_long_term.memory_long_term_base import MemoryLongTermBase
from src.llm.memory.memory_short_term.memory_short_term_type import MemoryTypeShortTerm
from src.llm.memory.memory_short_term.memory_short_term_base import MemoryShortTermBase

TAgentInput = TypeVar("TAgentInput")
TAgentOutput = TypeVar("TAgentOutput")


class AgentBase(ABC, Generic[
    TAgentInput, TAgentOutput
]):
    """Common base for every agent in the sandbox.
    It builds the context of the agent from the system prompt and the project instructions, and keeps the tools the agent may use.
    On top of the context it puts a context window, which the short term memory wraps.
    It runs the tool calls of the model and turns every result or error into a tool message, and invoke passes on_text on to the model so replies can be streamed.
    The model and everything the context was built from are kept, so subclasses can clone the agent without storing them again.
    Its trace records the creation and every tool call, subclasses add their own steps, and get_traces returns it with the traces of its context, window, memories, model and tools for the trace manager."""

    def __init__(self, system_prompt: MessageSystem, project_instructions: Optional[list[MessageSystem]],
            tools: list[ToolBase], config: AgentConfig, model: ModelBase) -> None:
        self._trace: TraceAgent = TraceFactory().create(TraceType.TRACE_AGENT)
        self._trace.start(
            "Creating the agent", agent = self, system_prompt = system_prompt, project_instructions = project_instructions,
            tools = tools, config = config, model = model
        )
        memory_factory: MemoryFactory = MemoryFactory()
        self._system_prompt: MessageSystem = system_prompt
        self._project_instructions: Optional[list[MessageSystem]] = project_instructions
        self._tools: list[ToolBase] = tools
        self._config: AgentConfig = config
        self._model: ModelBase = model
        self._context: Context = Context(
            system_prompt, project_instructions, config.context
        )
        self._context_window: ContextWindow = ContextWindow(
            self._context, config.max_context_tokens
        )
        self._short_term_memory: MemoryShortTermBase = memory_factory.create(
            MemoryTypeShortTerm.MEMORY_CONTEXT_WINDOW, self._context_window
        )
        self._long_term_memory: MemoryLongTermBase = memory_factory.create(
            MemoryTypeLongTerm.MEMORY_SQLITE, self._context_window
        )
        self._trace.end(f"The agent is ready to use {model.get_type().value} with the tools: {', '.join(tool.get_type().value for tool in tools) or 'none'}")

    def get_traces(self) -> list[TraceBase]:
        return [
            self._trace, *self._context.get_traces(), self._context_window.get_trace(),
            self._short_term_memory.get_trace(), self._long_term_memory.get_trace(),
            self._model.get_trace(), *[tool.get_trace() for tool in self._tools]
        ]

    def _execute_tools(self, response: MessageAI) -> list[MessageTool]:
        tools = {tool.get_type().value: tool for tool in self._tools}
        messages = list()
        for call in response.tool_calls:
            self._trace.start(f"Calling the tool {call.name}", call = call)
            try:
                tool = tools[call.name]
                output = tool.execute(tool.get_input_type().model_validate(call.arguments))
                content = output.model_dump_json() if isinstance(output, BaseModel) else str(output)
                messages.append(MessageTool(tool_call_id = call.id, content = content))
                self._trace.end(f"The tool {call.name} returned its result", message = messages[-1])
            except Exception as error:
                messages.append(MessageTool(tool_call_id = call.id, content = f"{type(error).__name__}: {error}", is_error = True))
                self._trace.fail(error, message = messages[-1])
        return messages

    @abstractmethod
    def invoke(self, input: TAgentInput, on_text: Optional[Callable[[str], None]] = None) -> TAgentOutput:
        raise NotImplementedError("Must be implemented")

    @abstractmethod
    def clone(self) -> AgentBase:
        raise NotImplementedError("Must be implemented")
