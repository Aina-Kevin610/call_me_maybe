import numpy
from typing import Any
import sys
from llm_sdk import Small_LLM_Model
from .parser import parser
from pprint import pprint


def generate(prompt: str, llm: Small_LLM_Model) -> list[int]:
    tokens = llm.encode(prompt)[0].tolist()
    for _ in range(20):
        best = numpy.argmax(llm.get_logits_from_input_ids(tokens))
        tokens.append(best)
    return llm.decode(tokens)

def output(filename: str, content: list[dict[str, Any]]) -> None:
    with open(filename, 'w') as f:
        f.write(str(content))

def main():
    prompt, definition = parser(sys.argv[4], sys.argv[2])

    llm = Small_LLM_Model()

    print(generate("hi, how are ", llm))

if __name__ == "__main__":
    main()
