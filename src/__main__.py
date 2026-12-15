import sys
from .parser_args import parse_args
from .load_store import load_func_defs, load_func_calling, store_results
from .models import FuncCallResult
from .builder import build_vocab, build_context
from .generator import choose_function_name, get_parameters
from llm_sdk.llm_sdk import Small_LLM_Model


def main() -> None:
    """
    Read the inputs, generate function calls and save them as JSON.

    Load the model once for all prompts. If a prompt fails, report the
    error and continue with the remaining prompts.
    """
    args = parse_args()

    try:
        prompts = load_func_calling(args.input)
        print(f"Loaded {len(prompts)} prompts")
        if not prompts:
            raise ValueError("No prompts available.")
        # for item in prompts:
        #    print(f"Prompt: {item.prompt}")

        functions = load_func_defs(args.functions_definition)
        print(f"\nLoaded {len(functions)} function definitions")
        if not functions:
            raise ValueError("No functions available.")
        # for f in functions:
        #    print(f"Function: {f.name}")

    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)

    try:
        model = Small_LLM_Model()
        vocab = build_vocab(model)
        # print(len(vocab))
        # print(repr(vocab[model.encode(" the")[0][0].item()]))
        # expected output ' the' with the leading space
    except Exception as error:
        print(f"Error while loading the model: {error}", file=sys.stderr)
        sys.exit(1)

    results: list[FuncCallResult] = []

    for item in prompts:
        try:
            context = build_context(item.prompt, functions)
            input_ids: list[int] = model.encode(context)[0].tolist()
            function = choose_function_name(model, input_ids, functions)

            input_ids += model.encode(', "parameters": {')[0].tolist()
            params = get_parameters(model, vocab, input_ids, function,
                                    item.prompt)
            results.append(FuncCallResult(prompt=item.prompt,
                                          name=function.name,
                                          parameters=params))
        except Exception as error:
            print(f"Error while processing prompt '{item.prompt}': "
                  f"{error}", file=sys.stderr)
            continue

    try:
        store_results(results, args.output)
    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nExecution interrupted.", file=sys.stderr)
        sys.exit(1)
