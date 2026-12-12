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
        vocab: dict[int, str], context: str,
        functions: list[FunctionDefinition]) -> FunctionDefinition:

    """
    Choose the best function name based on the given context and
    function definitions.
    """
    by_name = {f.name: f for f in functions}
    # solves the case where one function name is a prefix of another.
    # The loop keeps generating tokens until generated equals one of them
    # fn_add, fn_add_numbers -> targets = ['fn_add"', 'fn_add_numbers"']
    targets: list[str] = [name + '"' for name in by_name]
    # a pre-filtered shortlist of token_ids whose token's text is a substing
    # of any target
    candidates: dict[int, str] = {tid: s for tid, s in vocab.items()
                                  if s and any(s in t for t in targets)}

    input_ids: list[int] = model.encode(context)[0].tolist()
    generated: str = ""
    while generated not in targets:
        # if any of the targets starts with generated string + candidate's text
        # then that candidate's token_id is allowed
        allowed: list[int] = [tid
                              for tid, s in candidates.items()
                              if any(t.startswith(generated + s)
                                     for t in targets)]
        if not allowed:
            raise ValueError("No valid token while choosing function name")
        logits: list[float] = model.get_logits_from_input_ids(input_ids)
        best: int = pick_best_token(logits, allowed)
        generated += candidates[best]
        input_ids.append(best)
    # remove the trailing '"' from the generated string
    return by_name[generated[:-1]]


def get_parameters(
        model: Small_LLM_Model,
        vocab: dict[int, str], context: str,
        function: FunctionDefinition) -> dict[str, Any]:

    """
    Get the parameters for the given function based on the context.

    """
    
