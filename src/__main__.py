import sys
from .parser_args import parse_args
from .load_input import 


def main() -> None:
    args = parse_args()


    
if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nExecution interrupted.", file=sys.stderr)
        sys.exit(1)
