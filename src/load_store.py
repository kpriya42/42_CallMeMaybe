
import json
from typing import Any
from pathlib import Path
from .models import FunctionDefinition, FuncCallResult, FunctionCalling
from pydantic import ValidationError


def load_json(path: Path) -> Any:
    """
    Read a UTF-8 JSON file, allowing an optional byte order mark.

    Args:
        path: Location of the JSON file.

    Returns:
        The Python value represented by the JSON document.

    Raises:
        ValueError: If the file cannot be read or contains invalid JSON.
    """
    try:
        with open(path, encoding="utf-8-sig") as file:
            return json.load(file)
    except UnicodeDecodeError:
        raise ValueError(f"{path} is not valid UTF-8") from None
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Invalid JSON in {path} "
            f"(line {error.lineno}, col {error.colno}): {error.msg}") from None
    except FileNotFoundError:
        raise ValueError(f"File not found: {path}") from None
    except IsADirectoryError:
        raise ValueError(f"{path} is a directory, not a file") from None
    except PermissionError:
        raise ValueError(f"Permission denied reading {path}") from None
    except OSError as error:
        raise ValueError(f"Cannot read {path}: {error}") from None


def load_func_calling(path: Path) -> list[FunctionCalling]:
    """
    Load and validate the user's prompts.

    Args:
        path: JSON file containing a non-empty array of prompt objects.

    Returns:
        Validated prompts in their original order.

    Raises:
        ValueError: If the file cannot be read or the prompt data is invalid.
    """
    data = load_json(path)

    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a JSON array of prompts")
    if not data:
        raise ValueError(f"No prompts are defined in {path}")
    results = []
    for index, item in enumerate(data):
        try:
            results.append(FunctionCalling.model_validate(item))
        except ValidationError as error:
            raise ValueError(
                f"Invalid prompt #{index} in {path}: {error}") from None
    return results


def load_func_defs(path: Path) -> list[FunctionDefinition]:
    """
    Load the functions available to the model.

    Args:
        path: JSON file containing a non-empty array of function definitions.

    Returns:
        Validated function definitions in file order.

    Raises:
        ValueError: If the file cannot be read, a definition is invalid,
            the array is empty or two functions share a name.
    """
    data = load_json(path)

    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a JSON array")
    if not data:
        raise ValueError(f"No functions are defined in {path}")

    results: list[FunctionDefinition] = []
    already_seen: set[str] = set()
    for index, item in enumerate(data, start=1):
        try:
            func = FunctionDefinition.model_validate(item)
        except ValidationError as error:
            raise ValueError(
                f"Invalid function definition #{index} in {path}: {error}"
            ) from None
        if func.name in already_seen:
            raise ValueError(
                f"Duplicate function name '{func.name}' "
                f"(definition #{index}) in {path}") from None
        already_seen.add(func.name)
        results.append(func)
    return results


def store_results(results: list[FuncCallResult], path: Path) -> None:
    """
    Write the generated calls as a JSON array, replacing any existing file.

    Args:
        results: Function calls in the order they should appear.
        path: Output file path. Missing parent directories are created.

    Raises:
        ValueError: If the directory or file cannot be written.
    """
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
