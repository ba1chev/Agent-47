from abc import ABC


class ContextOperationBase(ABC):
    """Common base for every operation that changes a context.
    An operation is a single concrete step, for example removing or summarizing messages.
    Policies combine operations to react to a failure.
    Keeping all operations under one base lets the operation factory return any of them under one type.
    Subclasses implement one specific change to the context."""

    pass
