import argparse
from pathlib import Path
from .parser import Parser
from .process import Process


def get_path_to_input(arg: list[str] | None = None) -> dict[str, Path | str]:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--functions_definition",
        dest="definition",
        type=Path,
        default=Path("data/input/functions_definition.json"),
    )
    parser.add_argument(
        "--input",
        dest="calling",
        type=Path,
        default=Path("data/input/function_calling_tests.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/output/function_calling_results.json"),
    )

    args = parser.parse_args(arg)

    return {
        "definition": args.definition,
        "calling": args.calling,
        "output": args.output
    }


def main():
    try:
        path = get_path_to_input()
        p, d = Parser(path["calling"], path['definition']).parse()
        process = Process(p, d, path["output"])
        process.output()
    except Exception as e:
        print("Error - ", e)


if __name__ == "__main__":
    main()
