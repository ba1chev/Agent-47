from uuid import uuid4
from typing import Optional
from weakref import finalize
from subprocess import run, DEVNULL

from src.llm.tool.tool_type import ToolType
from src.llm.tool.tool_base import ToolBase
from src.llm.tool.tool_interpreter.tool_interpreter_input import ToolInterpreterInput
from src.llm.tool.tool_interpreter.tool_interpreter_config import ToolInterpreterConfig
from src.llm.tool.tool_interpreter.tool_interpreter_output import ToolInterpreterOutput


class ToolInterpreter(ToolBase[ToolInterpreterInput, ToolInterpreterOutput]):
    """Gives an agent a sandbox in which it can run shell commands, scripts and tests.
    The sandbox is a lightweight docker container that is started on the first call and reused by the next calls.
    The container runs as an unprivileged user on a read only system, with no capabilities, no network and strict limits.
    Only the working directory and the temporary directory can be written, and both live in memory and vanish with the container.
    The container is removed when stop is called or when the tool is garbage collected, and a clone always gets its own container."""

    def __init__(self, config: Optional[ToolInterpreterConfig] = None) -> None:
        super().__init__()
        self._config: ToolInterpreterConfig = config or ToolInterpreterConfig()
        self._container: Optional[str] = None
        self._finalizer: Optional[finalize] = None

    def get_type(self) -> ToolType:
        return ToolType.TOOL_INTERPRETER

    def get_description(self) -> str:
        return (
            "Runs a shell command in an isolated Linux sandbox with Python and returns its output, errors and exit code. "
            "Use it to run scripts, test code, inspect files or compute results instead of guessing them. "
            "The working directory /workspace keeps its files between calls. "
            f"The sandbox has {'network access' if self._config.network else 'no network access'}, "
            f"and every command is killed after {self._config.timeout_seconds} seconds."
        )

    def get_input_type(self) -> type[ToolInterpreterInput]:
        return ToolInterpreterInput

    def execute(self, input: ToolInterpreterInput) -> ToolInterpreterOutput:
        self._trace.start(f"Running the command: {input.command}", input = input, config = self._config)
        result = run(
            ["docker", "exec", self._get_container(), "timeout", "-s", "KILL", str(self._config.timeout_seconds), "sh", "-c", input.command],
            capture_output = True, text = True, errors = "replace", timeout = self._config.timeout_seconds + 10
        )
        output = ToolInterpreterOutput(
            stdout = result.stdout[-self._config.max_output_chars:],
            stderr = result.stderr[-self._config.max_output_chars:],
            exit_code = result.returncode,
            timed_out = result.returncode == 137
        )
        self._trace.end("The command timed out" if output.timed_out else f"The command exited with code {output.exit_code}", output = output)
        return output

    def stop(self) -> None:
        container = self._container
        self._trace.start(f"Stopping the sandbox {container}" if container else "Stopping the sandbox")
        if self._finalizer is not None:
            self._finalizer()
        self._container = None
        self._finalizer = None
        self._trace.end("The sandbox is removed" if container else "No sandbox was running")

    def clone(self) -> ToolInterpreter:
        return ToolInterpreter(self._config.model_copy(deep = True))

    def _get_container(self) -> str:
        if self._container is not None:
            return self._container
        name = f"agentb47-interpreter-{uuid4().hex[:12]}"
        self._trace.start(f"Starting the sandbox {name}", image = self._config.image)
        result = run([
            "docker", "run", "--detach", "--rm", "--name", name,
            "--network", "bridge" if self._config.network else "none",
            "--memory", self._config.memory, "--memory-swap", self._config.memory,
            "--cpus", str(self._config.cpus), "--pids-limit", str(self._config.max_processes),
            "--user", "65534:65534", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--read-only", "--tmpfs", "/workspace:rw,exec,size=256m,mode=1777", "--tmpfs", "/tmp:rw,size=64m,mode=1777",
            "--workdir", "/workspace", "--env", "HOME=/workspace",
            self._config.image, "sleep", "infinity"
        ], capture_output = True, text = True)
        if result.returncode != 0:
            raise RuntimeError(f"The sandbox could not be started: {result.stderr.strip()}")
        self._container = name
        self._finalizer = finalize(self, run, ["docker", "rm", "--force", name], stdout = DEVNULL, stderr = DEVNULL)
        self._trace.end("The sandbox is running")
        return name
