from enum import Enum


class ToolType(Enum):
    """Identifies each tool that an agent can give to a model.
    The value of a member is the name under which the model sees and calls the tool.
    The tool factory uses it to decide which tool class to build.
    Every new tool adds its own member here.
    The values must stay short and unique, because models pick tools by these names."""

    TOOL_INTERPRETER = "interpreter"
