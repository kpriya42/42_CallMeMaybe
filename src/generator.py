import json
import math
import re
from typing import Any

from llm_sdk.llm_sdk import Small_LLM_Model
from .models import FunctionDefinition


def pick_best_token(logits: list[float], allowed: list[int]) -> int:
    """
    Pick the best token from the allowed list based on the logits.
    """
    # Only look at the scores of the ids in allowed and pick the highest
    # This is the "constraint": the model can never choose a token that
    # would take the output outside the list of valid function names
    return max(allowed, key=lambda token_id: logits[token_id])


def choose_function_name(
        model: Small_LLM_Model,
        input_ids: list[int],
        functions: list[FunctionDefinition]) -> FunctionDefinition:

    """
    Choose the best function name based on the given context and
    function definitions.
    """
    # Include the closing quote so names can be prefixes of other names.
    choices = {f.name: model.encode(json.dumps(f.name)[1:])[0].tolist()
               for f in functions}
    position = 0
    while choices:
        allowed = list(dict.fromkeys(ids[position]
                                     for ids in choices.values()))
        if len(allowed) == 1:
            best = allowed[0]
        else:
            scores = model.get_logits_from_input_ids(input_ids)
            best = pick_best_token(scores, allowed)
        input_ids.append(best)
        choices = {name: ids for name, ids in choices.items()
                   if ids[position] == best}
        position += 1
        if len(choices) == 1:
            name, ids = next(iter(choices.items()))
            input_ids.extend(ids[position:])
            return next(f for f in functions if f.name == name)
    raise ValueError("No functions available")
