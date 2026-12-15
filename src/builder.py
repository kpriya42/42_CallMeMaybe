import json
from llm_sdk.llm_sdk import Small_LLM_Model
from .models import FunctionDefinition


def build_vocab(model: Small_LLM_Model) -> dict[int, str]:
    """
    Look up the text represented by each token in the model's vocabulary.

    Args:
        model: The model that provides the vocabulary file and decoder.

    Returns:
        A dictionary mapping each token ID to its decoded text.
    """
    with open(model.get_path_to_vocab_file(), encoding="utf-8") as f:
        ids = sorted(set(json.load(f).values()))
    return {tid: model.decode([tid]) for tid in ids}
    # with open(model.get_path_to_vocab_file(), encoding="utf-8") as f:
    #     vocalubary = json.load(f)
    # vocab: dict[int, str] = {}
    # for token_id in vocalubary.values():
    #     decoded_text = model.decode([token_id])
    #     if decoded_text:
    #         vocab[token_id] = decoded_text
    # return vocab


def build_context(prompt: str, functions: list[FunctionDefinition]) -> str:
    """
    Prepare the conversation that guides function selection.

    Args:
        prompt: The user's request.
        functions: Available functions and their parameter definitions.

    Returns:
        The instructions, function descriptions and request formatted as
        chat messages. The response ends at the opening quote of the
        function name so the model can continue from there.
    """

    tools = "\n".join(
        f.model_dump_json(include={"name", "description", "parameters"})
        for f in functions)

    # standing instructions for the model: who it is,
    # what it must do, what's the answer format and which tools exist
    system = (
        "You are a function-calling assistant. Given a user request, choose "
        "the single most appropriate function and fill in its arguments.\n"
        "Respond ONLY with a JSON object of the form "
        '{"name": <function name>, "parameters": {<arg>: <value>}}.\n\n'
        "Available functions:\n" + tools)

    # user: the actual request (prompt)
    # assistant: the model's turn. Leave it open {"name": "
    # skip "thinking" and answer directly
    return (
        "<|im_start|>system\n" + system + "<|im_end|>\n"
        "<|im_start|>user\n" + prompt + "<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        '{"name": "')
