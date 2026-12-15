import argparse


def parse_args() -> argparse.Namespace:
    """
    Read the file paths supplied on the command line.

    Returns:
        A namespace with functions_definition, input and output paths.
        Omitted options use the default paths under data/.
    """
    parser = argparse.ArgumentParser(
        description="Translate prompt into function calls.")

    parser.add_argument("--functions_definition",
                        type=str,
                        required=False,
                        default="data/input/functions_definition.json")
    parser.add_argument("--input",
                        type=str,
                        required=False,
                        default="data/input/function_calling_tests.json")
    parser.add_argument("--output",
                        type=str,
                        required=False,
                        default="data/output/function_calling_results.json")

    return parser.parse_args()
