import sys
from .parser_args import parse_args
from .load_store import load_func_defs, load_func_calling, store_results
from .models import FuncCallResult
from .builder import build_vocab
from llm_sdk.llm_sdk import Small_LLM_Model


def main() -> None:
    args = parse_args()

    try:
        prompts = load_func_calling(args.input)
        print(f"Loaded {len(prompts)} prompts")
        for item in prompts:
            print(f"Prompt: {item.prompt}")

        functions = load_func_defs(args.functions_definition)
        print(f"\nLoaded {len(functions)} function definitions")
        for f in functions:
            print(f"Function: {f.name}")

    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)

    try:
        model = Small_LLM_Model()
        # To Do
        # choose only 1 option - 
        # build a list of decoded text from vocabulary or 
        # build a mapping of token id and decoded text from model
        vocab = build_vocab(model)
        print(len(vocab))
        print(repr(vocab[model.encode(" the")[0][0].item()]))
        # expected output ' the' with the leading space

    except Exception as error:
        print(f"Error while loading the model: {error}", file=sys.stderr)
        sys.exit(1)

    #results: list[FuncCallResult] = []
    #for item in prompts:
    #    try:
    #        context = build_context(item.prompt, functions)
    #        function = choose_function_name(model, context)
    #        params: dict[str, str] = {}  # for now to test the function name
    #        #params = get_parameters(model)
    #        results.append(FuncCallResult(prompt=item.prompt,
    #                                      name=function.name,
    #                                      parameters=params))
    #    except Exception as error:
    #        print(f"Error while processing prompt '{item.prompt}': "
    #              f"{error}", file=sys.stderr)
    #        continue
    #store_results(results, args.output)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nExecution interrupted.", file=sys.stderr)
        sys.exit(1)
