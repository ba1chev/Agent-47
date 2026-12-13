from src.llm.trace.trace_type import TraceType
from src.llm.trace.trace_base import TraceBase
from src.llm.trace.trace_tool.trace_tool import TraceTool
from src.llm.trace.trace_agent.trace_agent import TraceAgent
from src.llm.trace.trace_model.trace_model import TraceModel
from src.llm.trace.trace_memory.trace_memory import TraceMemory
from src.llm.trace.trace_message.trace_message import TraceMessage
from src.llm.trace.trace_context.trace_context import TraceContext
from src.llm.trace.trace_factory.trace_factory_base import TraceFactoryBase


class TraceFactory(TraceFactoryBase):
    """Default factory for all traces in the sandbox.
    The requested TraceType member selects which trace class is instantiated.
    Each trace is created empty, with a new id and no spans.
    Supporting a new trace means adding a case here for its member.
    An unknown type raises an error instead of silently returning nothing."""

    def create(self, type: TraceType) -> TraceBase:
        match type:
            case TraceType.TRACE_AGENT:
                return TraceAgent()
            case TraceType.TRACE_MODEL:
                return TraceModel()
            case TraceType.TRACE_TOOL:
                return TraceTool()
            case TraceType.TRACE_CONTEXT:
                return TraceContext()
            case TraceType.TRACE_MEMORY:
                return TraceMemory()
            case TraceType.TRACE_MESSAGE:
                return TraceMessage()
            case _:
                raise ValueError(f"Unsupported trace type: {type}")
