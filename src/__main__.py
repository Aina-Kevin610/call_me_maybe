from unittest import result

import numpy
from typing import Any
import sys
from llm_sdk import Small_LLM_Model
from .parser import parser
from .prompt_manager import p_name_gen
from pprint import pprint


def generate(prompt: str, llm: Small_LLM_Model) -> list[int]:
    tokens = llm.encode(prompt)[0].tolist()
    # for _ in range(20):
    #     best = numpy.argmax(llm.get_logits_from_input_ids(tokens))
    #     tokens.append(best)
    # return llm.decode(tokens)
    result = ""
    while True:
        best = numpy.argmax(llm.get_logits_from_input_ids(tokens))
        tokens.append(best)
        result += llm.decode([best])
        if best == llm.encode("$")[0].tolist()[0]:
            break
    return result


def output(filename: str, content: list[dict[str, Any]]) -> None:
    with open(filename, 'w') as f:
        f.write(str(content))

def get_valid_name(definition: Any) -> dict[str, str]:
    valid = {}
    for d in definition:
        valid[d['name'] + "$"] = d['description'] + "$"
    return valid


def main():
    prompt, definition = parser(sys.argv[4], sys.argv[2])

    llm = Small_LLM_Model()
    valid_name = get_valid_name(definition)
    # pprint(valid_name)
    p = p_name_gen(valid_name, prompt[0]["prompt"])

    result = generate(p, llm)

    print("result: ", result)


if __name__ == "__main__":
    main()
