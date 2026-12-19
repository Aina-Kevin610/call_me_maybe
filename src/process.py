from llm_sdk import Small_LLM_Model
import numpy
from typing import Any
from pprint import pprint


class Process:
    def __init__(self, prompt, definition) -> None:
        self.model = Small_LLM_Model()
        self.definition = definition
        self.prompt = prompt
        self._prompt_token = []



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



    def run(self) -> None:
        self._fn_tokenizer()
        self._result_name = []
        # for p in self.prompt:
        #     pr = self._p_name_gen(self._fn_name_description, p)
        #     self._result_name.append(self._generate(pr))

        # print("resultat: ", self._result_name)
        self._prompt_tokenizer()
        print(self._prompt_token)