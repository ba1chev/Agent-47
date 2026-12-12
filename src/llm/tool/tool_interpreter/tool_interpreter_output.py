from pydantic import BaseModel, Field


class ToolInterpreterOutput(BaseModel):
    """Result of one command run by the interpreter tool.
    It keeps the output and the errors apart, together with the exit code of the command.
    A command that fails is still a normal result, because the model has to see why it failed.
    A command that runs too long is killed and marked as timed out.
    Long output is cut from the start, so the end of it is always kept."""

    stdout: str = Field(
        description = "What the command printed to the standard output."
    )
    stderr: str = Field(
        description = "What the command printed to the standard error."
    )
    exit_code: int = Field(
        description = "Exit code of the command, 0 means success."
    )
    timed_out: bool = Field(
        description = "Whether the command was killed because it ran longer than the timeout.",
        default = False
    )
