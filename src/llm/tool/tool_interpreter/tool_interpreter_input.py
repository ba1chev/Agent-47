from pydantic import BaseModel, Field


class ToolInterpreterInput(BaseModel):
    """Input of the interpreter tool, as the model fills it in.
    It holds a single shell command that runs inside the sandbox.
    Scripts are written to files and run with further commands, for example with a heredoc and python.
    Files stay in the working directory between calls, so the model can build on its earlier work.
    The descriptions of the fields are sent to the model as part of the tool schema."""

    command: str = Field(
        description = "Shell command to run in the sandbox, in the working directory /workspace. Files created here stay available for the next commands.",
        min_length = 1
    )
