from abc import ABC
from pydantic import BaseModel


class ModelConfig(ABC, BaseModel):
    """Abstract base for the generation settings of a single model.
    It defines no fields of its own, because every model supports a different set of options and defaults.
    Each concrete model has its own subclass that declares exactly the settings it understands.
    A model receives its config when it is created and reads the values on every call.
    Being a pydantic model, every subclass validates its values as soon as it is constructed."""
