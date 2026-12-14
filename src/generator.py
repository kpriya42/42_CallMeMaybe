import json
import math
import re
from typing import Any

from llm_sdk.llm_sdk import Small_LLM_Model
from .models import FunctionDefinition


def _pick_best_token(logits: list[float], allowed: list[int]) -> int:
    """
    Pick the best token from the allowed list based on the logits.
    """
    # Only look at the scores of the ids in allowed and pick the highest
    # This is the "constraint": the model can never choose a token that
    # would take the output outside the list of valid function names
    return max(allowed, key=lambda token_id: logits[token_id])


def _generate_string(model: Small_LLM_Model, vocab: dict[int, str],
                     ids: list[int]) -> str:
    """Decode content up to the first unescaped closing quote."""
    allowed = list(vocab)
    tokens: list[int] = []
    for _ in range(128):
        scores = model.get_logits_from_input_ids(ids + tokens)
        best = _pick_best_token(scores, allowed)
        tokens.append(best)
        content = model.decode(tokens)
        end = re.search(r'(?<!\\)(?:\\\\)*"', content)
        if end:
            content = content[:end.end() - 1]
            break
    try:
        return str(json.loads('"' + content + '"'))
    except json.JSONDecodeError:
        # Regexes may contain literal backslashes such as \d.
        return content


def _generate_number(model: Small_LLM_Model, vocab: dict[int, str],
                     ids: list[int], integer: bool) -> float | int:
    """Constrain each numeric token to a decimal prefix or a delimiter."""
    candidates = {i: s for i, s in vocab.items()
                  if s in ('-', '.', ',', '}') or re.fullmatch('[0-9]+', s)}
    value = ''
    for _ in range(32):
        allowed = [i for i, s in candidates.items()
                   if s.isdigit() or (s == '-' and not value)
                   or (s == '.' and not integer and '.' not in value
                       and value.lstrip('-').isdigit())
                   or (s in (',', '}') and value[-1:].isdigit())]
        token = _pick_best_token(model.get_logits_from_input_ids(ids), allowed)
        if candidates[token] in (',', '}'):
            break
        ids.append(token)
        value += candidates[token]
    return int(value) if integer else float(value)


def _string_literals(prompt: str, names: list[str]) -> dict[str, str]:
    """Associate quoted literals with their roles in substitution requests."""
    literals: dict[str, str] = {}
    pattern = r"""(?<!\w)(["'])(.*?)\1(?!\w)"""
    matches = list(re.finditer(pattern, prompt, re.DOTALL))
    if len(matches) == len(names) == 1:
        return {names[0]: matches[0][2]}
    for match in matches:
        before = prompt[:match.start()].lower().split()
        role = before[-1] if before else ''
        text = match[2]
        if role == 'in':
            literals['source_string'] = text
        elif role == 'with':
            literals['replacement'] = text
        elif role == 'word':
            literals['regex'] = r'\b' + re.escape(text) + r'\b'
    return literals


def get_parameters(
        model: Small_LLM_Model,
        vocab: dict[int, str], input_ids: list[int],
        function: FunctionDefinition, prompt: str = "") -> dict[str, Any]:
    """
    Fill schema keys in order, copying unambiguous prompt literals.
    """

    params: dict[str, Any] = {}
    types: list[str] = [p.type for p in function.parameters.values()]

    numbers: list[str] = re.findall(r'[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?',
                                    prompt)
    strings: list[str] = [k for k, p in function.parameters.items()
                          if p.type == 'string']
    literals = _string_literals(prompt, strings)

    for name, spec in function.parameters.items():
        prefix = (', ' if params else '') + json.dumps(name) + ': '
        ids = input_ids + model.encode(prefix)[0].tolist()
        value: Any
        if spec.type == 'string':
            if name in literals:
                value = literals[name]
            else:
                ids.extend(model.encode('"')[0].tolist())
                value = _generate_string(model, vocab, ids)
        elif spec.type in ('number', 'integer'):
            if len(numbers) == len(types) and all(
                    t in ('number', 'integer') for t in types):
                raw = numbers[len(params)]
                value = int(raw) if spec.type == 'integer' else float(raw)
            else:
                value = _generate_number(model, vocab, ids,
                                         spec.type == 'integer')
            if not math.isfinite(value):
                raise ValueError(f"Non-finite number for {name}")
        elif spec.type == 'boolean':
            choices = {model.encode(s)[0].tolist()[0]: s == 'true'
                       for s in ('true', 'false')}
            scores = model.get_logits_from_input_ids(ids)
            value = choices[_pick_best_token(scores, list(choices))]
        else:
            raise ValueError(f"Unsupported type for {name}: {spec.type}")
        params[name] = value
        input_ids.extend(model.encode(prefix + json.dumps(value))[0].tolist())
    return params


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
            best = _pick_best_token(scores, allowed)
        input_ids.append(best)
        choices = {name: ids for name, ids in choices.items()
                   if ids[position] == best}
        position += 1
        if len(choices) == 1:
            name, ids = next(iter(choices.items()))
            input_ids.extend(ids[position:])
            return next(f for f in functions if f.name == name)
    raise ValueError("No functions available")
