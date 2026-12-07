import sys
from .parser_args import parse_args
from .load_input import load_func_defs, load_func_calling
#from llm_sdk.llm_sdk import Small_LLM_Model


def main() -> None:
    args = parse_args()

    prompts = load_func_calling(args.input)
    functions = load_func_defs(args.functions_definition)
    print(f"Loaded {len(prompts)} prompts and {len(functions)} function \
            definitions from input files")

    #model = Small_LLM_Model()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nExecution interrupted.", file=sys.stderr)
        sys.exit(1)
