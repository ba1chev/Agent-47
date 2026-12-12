from enum import Enum


class ContextOperationType(Enum):
    """Identifies each operation that can change a context.
    An operation is a single concrete step, such as removing or trimming messages.
    Every concrete operation class has a matching member here.
    The operation factory uses it to decide which operation class to build.
    Supporting a new operation starts with adding a member here."""

    REMOVE = "remove"
    KEEP_LATEST = "keep_latest"
    TRIM = "trim"
