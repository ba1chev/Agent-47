from abc import ABC
from enum import Enum


class ModelType(ABC, Enum):
    """Identifies which model provider an agent should use.
    Each member maps to one concrete implementation of ModelBase.
    It lets the provider be chosen through configuration instead of being hard-coded in the agent.
    Adding a new provider means adding a member here and a matching model class.
    The numeric values carry no meaning of their own and only need to be unique."""

    MODEL_OLLAMA = 0