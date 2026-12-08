
import json
from typing import Any
from pathlib import Path
from .models import FunctionDefinition, FuncCallResult, FunctionCalling
from pydantic import ValidationError


def load_json(path: Path) -> Any:
    try:
        with open(path, encoding="utf-8") as file:
            return json.load(file)
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON in {path} (line {error.lineno})")
    except FileNotFoundError:
        raise ValueError(f"File not found: {path}")
    except OSError:
        raise ValueError(f"Cannot read {path}")


def load_func_calling(path: Path) -> list[FunctionCalling]:
    data = load_json(path)
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain prompt in JSON format")
    if not data:
        raise ValueError(f"No prompts are defined in {path}")
    try:
        loaded_results = []
        for item in data:
            validated = FunctionCalling.model_validate(item)
            loaded_results.append(validated)
        return loaded_results
    except ValidationError as error:
        raise ValueError(f"Invalid prompt in {path}: {error}") from None


def load_func_defs(path: Path) -> list[FunctionDefinition]:
    data = load_json(path)

    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a JSON array")
    if not data:
        raise ValueError(f"No functions are defined in {path}")

    try:
        loaded_results = []
        for item in data:
            validated = FunctionDefinition.model_validate(item)
            loaded_results.append(validated)
        return loaded_results
    except ValidationError as error:
        raise ValueError(f"Invalid function definition "
                         f"in {path}: {error}") from None


def store_results(results: list[FuncCallResult], path: Path) -> None:
    data = [result.model_dump() for result in results]
    try:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as file:
            json.dump(data,
                      file,
                      indent=2,
                      ensure_ascii=False)
    except OSError as err:
        raise ValueError(f"Cannot write output in {path}: {err}") from None
