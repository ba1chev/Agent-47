from enum import Enum


class MemoryType(Enum):
    """Abstract base for the enums that identify memories.
    It has no members, so it cannot be used directly and only serves as a common parent.
    Each kind of memory defines its own subclass that lists its implementations.
    The top level factory recognises the kind by the subclass of the value it receives.
    Adding a new kind of memory means adding a new subclass of this enum and a matching factory."""
