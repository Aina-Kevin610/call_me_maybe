from llm_sdk import Small_LLM_Model
import numpy
from typing import Any
from pprint import pprint


class Process:
    def __init__(self, prompt, definition) -> None:
        self.model = Small_LLM_Model()
        self.definition = definition
        self.prompt = prompt


    def _mask(self, logits: Any) -> list[float]:
        logits = numpy.asarray(logits)
        x = numpy.full_like(logits, -numpy.inf, dtype = float)
        x[self._fn_name_token] = logits[self._fn_name_token]
        return x


    def _generate(self, prompt: str) -> str:
        tokens = self.model.encode(prompt)[0].tolist()
        result = []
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



    def _prompt_tokenizer(self) -> None:
        for prompt in self.prompt:
            self._prompt_token.append(self.model.encode(prompt['prompt'])[0].tolist())



    def _p_name_gen(self, valid: dict[str, str], user_prompt: str) -> str:
        functions = "\n".join(
            f"- {name}: {description}" for name, description in valid.items()
        )
        return (
            "Choose the single candidate that best matches the user's request.\n"
            "Candidates:\n"
            f"{functions}\n"
            "Return only its exact name followed by '$'. "
            "Do not return arguments, quotes, or explanations.\n"
            f"Request: {user_prompt}\n"
            "Function:"
        )


    def _get_param(self, name: str) -> dict[str, dict[str, str]]:
        for d in self.definition:
            if d['name'] == name:
                return d['parameters']


    def _p_param_gen(self, name: str, user_prompt: str) -> str:
        prompt = (
            "You are a JSON parameter generation wizard.\n"
            "Extract the required values by strictly adhering to "
            "the specified parameters, without making any modifications."
            "Match a regular expression pattern within a string if it "
            "corresponds to the user's request"
            "(e.g.: digit-> regex=[0-9]+; subscription: regex=subscribe).\n\n"
            "Parameters:"
        )
        for parameter in self._get_param(name):
            prompt += (
                f"- {parameter['name']}: "
                f"{parameter['type']}"
            )
        prompt += (
            f"\nUser request: {user_prompt}\n"
            "Generated parameters:"
        )
        return prompt


    def run(self) -> None:
        self._fn_tokenizer()
        self._result_name = []
        for p in self.prompt:
            pr_name = self._p_name_gen(self._fn_name_description, p)            
            name_func = self._generate(pr_name)
            pr_param = self._p_param_gen(name_func, p)

            

        # print("resultat: ", self._result_name)
        # print(self._prompt_token)