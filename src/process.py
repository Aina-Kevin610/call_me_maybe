from llm_sdk import Small_LLM_Model
import numpy
from typing import Any
from pprint import pprint


class Process:
    def __init__(self, prompt, definition):
        self.model = Small_LLM_Model()
        self.definition = definition
        self.prompt = prompt

    def _mask(self, logits: Any) -> list[float]:
        x = numpy.full(numpy.asarray(logits), -numpy.inf, dtype = float)
        print(x)

    def _generate(self, prompt: str):
        tokens = self.model.encode(prompt)[0].tolist()
        result = ""
        max_token = 10
        for i in range(max_token):
            logits = self.model.get_logits_from_input_ids


        # while result not in function_names:
        #     logits = mod.get_logits_from_input_ids(tokens)
        #     self._mask(logits)
        #     best = numpy.argmax(logits)
        #     tokens.append(best)
        #     # print(llm.decode([best]))
        #     result += [best]
        return result

    def _fn_tokenizer(self) -> list[int]:
        self.fn_name_token = []
        for d in self.definition:
            self.fn_name_token.append(
                self.model.encode(d["name"])[0].tolist()
            )

    def _p_name_gen(valid: dict[str, str], user_prompt: str) -> str:
        prompt = "You are a function-calling assistant. Given a user request, select the single" \
                "best function from the list below and extract its arguments." \
                "Available functions:" \
                f"{valid}" \
                "Rules:" \
                "- generate only the function name" \
                "- Choose exactly one function name from the list. Never invent a function name." \
                "- Pick the function whose description best matches the user's intent and add '$' at the end of the function name." \
                "Examples:" \
                'Request: "What is the sum of 2 and 3?"' \
                'Output: fn_add_numbers' \
                'Request: "Reverse the string \'hello\'"' \
                'Output: fn_reverse_string' \
                f'Request: {user_prompt}' \
                'Output:"'
        return prompt

    def run(self) -> None:
        self.fn_tokenizer()
        self._generate()