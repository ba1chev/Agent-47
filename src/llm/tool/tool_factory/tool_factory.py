from src.llm.tool.tool_type import ToolType
from src.llm.tool.tool_base import ToolBase
from src.llm.tool.tool_factory.tool_factory_base import ToolFactoryBase
from src.llm.tool.tool_interpreter.tool_interpreter import ToolInterpreter


class ToolFactory(ToolFactoryBase):
    """Default factory for all tools.
    The requested ToolType member selects which tool class is instantiated.
    Each tool is created with its default settings.
    Supporting a new tool means adding a case here for its member.
    An unknown type raises an error instead of silently returning nothing."""

    def create(self, type: ToolType) -> ToolBase:
        match type:
            case ToolType.TOOL_INTERPRETER:
                return ToolInterpreter()
            case _:
                raise ValueError(f"Unsupported tool type: {type}")
