from pydantic import BaseModel, Field


class ToolInterpreterConfig(BaseModel):
    """Settings of the sandbox in which the interpreter tool runs commands.
    The sandbox is a container started from the image below, with strict limits on memory, processor, processes and time.
    By default it has no network, so code written by a model cannot reach the outside world.
    The output of every command is cut to a maximum length, so a noisy command does not flood the context.
    Changing these settings makes it easy to give different agents more or less freedom."""

    image: str = Field(
        description = "Container image the sandbox is started from. It must contain sh and timeout.",
        default = "python:3.13-slim"
    )
    timeout_seconds: int = Field(
        description = "Longest time a single command may run before it is killed.",
        default = 30,
        gt = 0
    )
    memory: str = Field(
        description = "Memory limit of the sandbox in the format of docker, for example 512m.",
        default = "512m"
    )
    cpus: float = Field(
        description = "Number of processor cores the sandbox may use.",
        default = 1.0,
        gt = 0
    )
    max_processes: int = Field(
        description = "Largest number of processes inside the sandbox, which stops fork bombs.",
        default = 128,
        gt = 0
    )
    network: bool = Field(
        description = "Whether the sandbox can reach the network. False cuts it off completely.",
        default = False
    )
    max_output_chars: int = Field(
        description = "Largest number of characters kept from the output and from the errors of a command. The end is kept, because it usually holds the result or the error.",
        default = 10000,
        gt = 0
    )
