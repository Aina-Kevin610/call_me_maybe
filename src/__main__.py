from .process import Process
from .parser import Parser, ParseError
from pydantic import ValidationError
import sys

def get_path_to_input(arg: list[str] = sys.argv) -> dict[str, str]:
    if len(arg) != 7:
        print(len(arg))
        raise TypeError(f"invalid argument")
    if arg[1] != "--functions_definition":
        raise TypeError(f"flag not valid {arg[1]}")
    if arg[3] != "--input":
        raise TypeError(f"flag not valid {arg[3]}")
    if arg[5] != "--output":
        raise TypeError(f"flag not valid {arg[5]}")

    return{
        "definition": arg[2],
        "calling": arg[4],
        "output": arg[6]
    }
    

def main():
    try:
        path = get_path_to_input()
        p, d = Parser(path["calling"], path['definition']).parse()
        process = Process(p, d)
        process.run()
    except (ParseError, ValidationError, Exception, BaseException) as e:
        print("Error - ", e)

if __name__ == "__main__":
    main()
    