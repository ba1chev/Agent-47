from enum import Enum


class ModelType(Enum):
    """Abstract base for the enums that identify models.
    It has no members, so it cannot be used directly and only serves as a common parent.
    Each provider defines its own subclass that lists the models it can run.
    The top level factory recognises the provider by the subclass of the value it receives.
    Adding a new provider means adding a new subclass of this enum and a matching factory."""
