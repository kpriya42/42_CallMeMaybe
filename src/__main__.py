import sys
from .parser_args import parse_args
from .load_store import load_func_defs, load_func_calling
from .models import FuncCallResult
from llm_sdk.llm_sdk import Small_LLM_Model


def main() -> None:
    args = parse_args()

    prompts = load_func_calling(args.input)
    functions = load_func_defs(args.functions_definition)
    print(f"Loaded {len(prompts)} prompts and {len(functions)} function"
          f"definitions from input files")

    model = Small_LLM_Model()
    
    results: list[FuncCallResult] = []

    for item in prompts:
        function = get_function_name(model)
        params = get_parameters(model)
        results.append(FuncCallResult(prompt=item.prompt,
                                      name=function.name,
                                      parameters=params))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nExecution interrupted.", file=sys.stderr)
        sys.exit(1)
