from .process import Process
from .parser import Parser, ParseError
from pydantic import ValidationError
import sys

def main():
    try:
        Parser(sys.argv[4], sys.argv[2]).parse()
        # process = Process(p, d)
        # process.run()
    except (ParseError, ValidationError, Exception, BaseException) as e:
        print("Error - ", e)

if __name__ == "__main__":
    main()
    