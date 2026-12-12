from enum import Enum


class ContextOperationType(Enum):
    """Identifies each operation that can change a context.
    An operation is a concrete step such as removing, trimming or summarizing messages.
    The operation factory uses it to decide which operation class to build.
    It has no members yet because no operations exist so far.
    Supporting a new operation starts with adding a member here."""

    pass
