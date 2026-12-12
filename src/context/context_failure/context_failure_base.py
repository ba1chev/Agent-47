from abc import ABC
from pydantic import BaseModel


class ContextFailureBase(ABC, BaseModel):
    pass