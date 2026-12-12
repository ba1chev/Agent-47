from abc import ABC


class ContextFailurePolicyBase(ABC):
    """Common base for every policy that handles a context failure.
    A policy decides what happens to the context once its failure is detected.
    Keeping all policies under one base lets the policy factory return any of them under one type.
    Different policies for the same failure can be swapped to compare strategies.
    Subclasses implement the reaction to one specific failure."""

    pass
