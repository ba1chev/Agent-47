from enum import Enum


class AgentType(Enum):
    """Lists the agents that can be created in the sandbox.
    Each member maps to one concrete subclass of AgentBase.
    The agent factory uses it to decide which agent class to build.
    Adding a new agent means adding a member here, an agent class and a factory case.
    The values are plain strings, so they read well in logs and in the chat form."""

    AGENT_CHAT = "chat"
    AGENT_CODE = "code"
