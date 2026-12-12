from enum import Enum


class AgentType(Enum):
    """Abstract base for the enums that identify agents.
    It has no members, so it cannot be used directly and only serves as a common parent.
    Each kind of agent will define its own subclass that lists its implementations.
    A future agent factory will recognise the kind by the subclass of the value it receives.
    Adding a new kind of agent means adding a new subclass of this enum."""
