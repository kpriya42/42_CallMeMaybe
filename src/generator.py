import json
import math
import re
from typing import Any

from llm_sdk.llm_sdk import Small_LLM_Model
from .models import FunctionDefinition


def _pick_best_token(logits: list[float], allowed: list[int]) -> int:
    """
    Return the allowed token ID with the highest score.

    Args:
        logits: The model's next-token scores, indexed by token ID.
        allowed: Token IDs that can be chosen at this step.

    Raises:
        ValueError: If no token IDs are allowed.
    """
    # Only look at the scores of the ids in allowed and pick the highest
    # This is the "constraint": the model can never choose a token that
    # would take the output outside the list of valid function names
    return max(allowed, key=lambda token_id: logits[token_id])


def _generate_string(model: Small_LLM_Model, vocab: dict[int, str],
                     ids: list[int]) -> str:
    """
    Generate a string argument one token at a time.

    Args:
        model: The model that scores and decodes tokens.
        vocab: Mapping of available token IDs to text.
        ids: Conversation tokens up to and including the opening quote.

    Returns:
        Text up to the first unescaped closing quote or the 128-token
        limit. If JSON decoding fails, keep the original text so that
        backslashes in regular expressions are preserved.
    """
    allowed = list(vocab)
    tokens: list[int] = []
    for _ in range(128):
        scores = model.get_logits_from_input_ids(ids + tokens)
        best = _pick_best_token(scores, allowed)
        tokens.append(best)
        content = model.decode(tokens)
        # Previous character must not be a backslash
        # Allow zero or more pairs of backslashes
        # Match a double quotation mark
        end = re.search(r'(?<!\\)(?:\\\\)*"', content)
        if end:
            # If a closing quotation mark is found,
            # remove it and any text following it
            content = content[:end.end() - 1]
            break
    try:
        # convert JSON escape sequences into their
        # corresponding Python characters
        return str(json.loads('"' + content + '"'))
    except json.JSONDecodeError:
        # Regexes may contain literal backslashes such as \d.
        return content


def _generate_number(model: Small_LLM_Model, vocab: dict[int, str],
                     ids: list[int], integer: bool) -> float | int:
    """
    Generate a number by allowing only tokens that fit its current form.

    Args:
        model: The model that scores possible next tokens.
        vocab: Mapping used to identify digits, signs and punctuation.
        ids: Context tokens. Each chosen numeric token is appended here.
        integer: If true, exclude the decimal point and return an integer.

    Returns:
        An integer or float built from the tokens before a comma, closing
        brace or the 32-token limit.
    """
    candidates = {i: s for i, s in vocab.items()
                  if s in ('-', '.', ',', '}') or re.fullmatch('[0-9]+', s)}
    value = ''
    for _ in range(32):
        allowed = [i for i, s in candidates.items()
                   if s.isdigit()
                   # - only at beginning
                   or (s == '-' and not value)
                   # decimal point only for float, only once
                   or (s == '.' and not integer and '.' not in value
                       # ensure digits exits before decimal point
                       and value.lstrip('-').isdigit())
                   # allow number to terminate
                   or (s in (',', '}')
                       # terminate only after a digit
                       and value[-1:].isdigit())]
        token = _pick_best_token(model.get_logits_from_input_ids(ids), allowed)

        if candidates[token] in (',', '}'):
            # If the model selects a comma or closing brace,
            # the number is complete
            break
        ids.append(token)
        value += candidates[token]
    return int(value) if integer else float(value)


def _string_literals(prompt: str, names: list[str]) -> dict[str, str]:
    """
    Match quoted text in the prompt to string parameters.

    Args:
        prompt: The user's request, including any quoted text.
        names: Names of the selected function's string parameters.

    Returns:
        A dictionary of values found in the prompt. A single quoted
        value goes to the only string parameter when there is one.
        For substitutions, the preceding words "in", "with" and "word"
        identify the source text, replacement and whole-word pattern.
    """
    literals: dict[str, str] = {}
    # a regular expression that searches for text enclosed
    # within matching single or double quotation marks
    pattern: str = r"""(?<!\w)(["'])(.*?)\1(?!\w)"""
    matches = list(re.finditer(pattern, prompt, re.DOTALL))

    # Exactly one quoted string was found in the prompt.
    # Exactly one string parameter is required by the function
    if len(matches) == len(names) == 1:
        parameter_name = names[0]
        match = matches[0]
        parameter_value = match.group(2)
        return {parameter_name: parameter_value}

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
    Fill the selected function's arguments in declaration order.

    Copy numbers and quoted text from the prompt when possible. Ask the
    model for remaining values using the arguments already filled in.

    Args:
        model: The model used to encode text and score possible tokens.
        vocab: Mapping from token IDs to text for generating values.
        input_ids: Context tokens, extended with each completed argument.
        function: The definition that specifies argument names and types.
        prompt: Original request to search for numbers and quoted text.

    Returns:
        A dictionary of argument names and typed values. Parameters
        declared as number use floats, even for whole numbers.

    Raises:
        ValueError: If a type is unsupported or a number is invalid.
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
    Select a function by restricting each token to the available names.

    Ask the model to choose only when several tokens are possible.
    Once a single name remains, append the rest of it directly.

    Args:
        model: The model that encodes names and scores possible tokens.
        input_ids: Context tokens, extended with the selected name and
            its closing quote.
        functions: Function definitions the model can choose from.

    Returns:
        The complete definition of the selected function.

    Raises:
        ValueError: If no functions are available.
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
