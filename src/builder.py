import json
from llm_sdk.llm_sdk import Small_LLM_Model
from .models import FunctionDefinition


def build_vocab(model: Small_LLM_Model) -> dict[int, str]:
    """
    Build a vocabulary mapping from the given model.

    Args:
        model: The model from which to extract the vocabulary.
    Returns:
        dict[int, str]: A dictionary mapping token IDs to their corresponding decoded text.
    """
    with open(model.get_path_to_vocab_file(), encoding="utf-8") as f:
        vocabulary = json.load(f)
    vocab: dict[int, str] = {}
    for token_id in vocabulary.values():
        decoded_text = model.decode([token_id])
        vocab[token_id] = decoded_text
    return vocab

#def build_context(prompt: str, functions: list[FunctionDefinition]) -> str:
#    """
#    Build a context string for the given prompt and function definitions.

#    Args:
#        prompt (str): The prompt string.
#        functions (list[FunctionDefinition]): A list of function definitions.
    
#    Returns:
#        str: A context string that includes the prompt and function definitions.
#    """
#    
