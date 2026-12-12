from abc import ABC, abstractmethod

from src.llm.tool.tool_type import ToolType
from src.llm.tool.tool_base import ToolBase


class ToolFactoryBase(ABC):
    """Common interface for factories that build tools.
    It turns a ToolType into a ready to use implementation of ToolBase.
    Agents ask a factory for their tools instead of importing concrete classes.
    This keeps the choice of a concrete tool in one place.
    Subclasses must implement create and decide how each tool is built."""

    @abstractmethod
    def create(self, type: ToolType) -> ToolBase:
        raise NotImplementedError("Must be implemented")
