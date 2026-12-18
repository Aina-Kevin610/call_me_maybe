from .process import Process
from .parser import parser
import sys

def main():
    p, d = parser(sys.argv[4], sys.argv[2])
    process = Process(p, d)
    process.run()

if __name__ == "__main__":
    main()
