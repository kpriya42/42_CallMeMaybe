from typing import Any
from pydantic import BaseModel


class FunctionCalling(BaseModel):
    prompt: str


class ParamDef(BaseModel):
    type: str


class FunctionDefinition(BaseModel):
    name: str
    description: str
    parameters: dict[str, ParamDef]
    returns: dict[str, str]


class FuncCallResult(BaseModel):
    prompt: str
    name: str
    # parameters: dict[str, float | int | str | bool]
    parameters: dict[str, Any]
