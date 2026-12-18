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
        logits = numpy.asarray(logits)
        x = numpy.full_like(logits, -numpy.inf, dtype = float)
        x[self._fn_name_token] = logits[self._fn_name_token]
        return x

    def _generate(self, prompt: str):
        tokens = self.model.encode(prompt)[0].tolist()
        result = []
        max_token = 10
        while 1:
            logits = self.model.get_logits_from_input_ids(tokens)
            masked_logits = self._mask(logits)
            best_token = numpy.argmax(masked_logits)
            if best_token == self.model.encode('$'):
                break
            tokens.append(best_token)
            result.append(best_token)            

        return self.model.decode(result)

    def _fn_tokenizer(self) -> None:
        self._fn_name_token = []
        for d in self.definition:
            self._fn_name_token.extend(
                self.model.encode(d["name"] + '$')[0].tolist()
            )

        self._fn_name_description = {}
        for d in self.definition:
            self._fn_name_description[d['name']] = d['description']

    def _p_name_gen(self, valid: dict[str, str], user_prompt: str) -> str:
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
        self._fn_tokenizer()
        self._result_name = []
        for p in self.prompt:
            pr = self._p_name_gen(self._fn_name_description, p)
            print(self._result_name)
            self._result_name.append(self._generate(pr))

        # print(self._result_name)
        