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


    def _generate(self, prompt: str, category: str) -> str:
        tokens = self.model.encode(prompt)[0].tolist()
        stop_marker = "$" if category == "name" else " </output"
        stop_token_ids = self.model.encode(stop_marker)[0].tolist()
        result = []
        for _ in range(128):
            logits = self.model.get_logits_from_input_ids(tokens)
            if category == "name":
                masked_logits = self._mask(logits)
            elif category == "params":
                masked_logits = logits
            else:
                raise ValueError(f"Unknown generation category: {category}")

            best_token = int(numpy.argmax(masked_logits))
            tokens.append(best_token)
            if tokens[-len(stop_token_ids):] == stop_token_ids:
                marker_prefix_length = len(stop_token_ids) - 1
                if marker_prefix_length:
                    del result[-marker_prefix_length:]
                break
            result.append(best_token)
        else:
            raise RuntimeError(
                f"Generation did not produce the '{stop_marker}' stop marker within 128 tokens"
            )

        decoded = self.model.decode(result)
        return decoded.strip() if category == "params" else decoded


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

    def _p_param_gen(self, name: str, user_prompt: str) -> str:
        function = next(
            (definition for definition in self.definition if definition["name"] == name),
            None,
        )
        if function is None:
            raise ValueError(f"Unknown function: {name}")

        parameters = function["parameters"]
        parameter_list = "\n".join(
            f"- {parameter_name}: {parameter['type']}"
            for parameter_name, parameter in parameters.items()
        )
        regex_instruction = ""
        if "regex" in parameters:
            regex_instruction = (
                "For the regex parameter, provide a regular expression that matches "
                "the requested target in the source text. Examples: digits -> [0-9]+; "
                "vowels -> [aeiouAEIOU]; the literal word 'subscribe' -> subscribe. "
                "Do not return a replacement value as the regex.\n"
            )

        function_instruction = (
            "For square-root functions, return the requested number as a "
            'key-value pair using its parameter name, e.g. {"a":16} for a '
            "square root of 16; do not return only the number or its root.\n"
            "When the requested replacement is an asterisk or asterisks, use "
            "the literal character '*' as the replacement, not the word "
            "'asterisk' or 'asterisks'.\n"
        )

        return (
            "<|im_start|>system\n"
            "Extract parameter values from the user's request using the listed "
            "parameter schema.\n"
            "Return exactly one valid JSON object with exactly one key for each "
            "listed parameter. Use the parameter names as JSON keys and their "
            "extracted values as values; do not return an array. For example, "
            'a string parameter named name with value shrek is {"name":"shrek"}.\n'
            "Treat the listed parameters as a strict allowlist: output every listed "
            "key exactly once and never add any other key. In particular, include a "
            "regex key only when regex appears in the listed parameters.\n"
            "Use values matching the declared types and valid JSON syntax: strings "
            "must use double quotes, numbers must not be quoted, and booleans must "
            "be true or false. Never calculate, solve, simplify, or transform "
            "parameter values. Copy numeric/integer values literally from the "
            "request: for a sum of 2 and 3, use the arguments 2 and 3, not 5; for a "
            "square root of 16, use 16, not 4. Do not invent values; use null when "
            "a required value cannot be determined.\n"
            "Do not include a function or tool name, explanation, or markdown.\n"
            f"{regex_instruction}"
            f"{function_instruction}"
            "After the JSON object, output </output> exactly once as the final "
            "marker. Do not output anything after that marker.\n"
            "<|im_end|>\n"
            "<|im_start|>user\n"
            f"Parameters:\n{parameter_list}\n"
            f"Request: {user_prompt}\n"
            "<|im_end|>\n"
            "<|im_start|>assistant\n"
            "<output> "
        )


    def run(self) -> list[dict[str, Any]]:
        self._fn_tokenizer()
        self._result = []
        for p in self.prompt:
            _result_p = {}
            pr_name = self._p_name_gen(self._fn_name_description, p["prompt"])
            name_func = self._generate(pr_name, category = "name")
            pr_param = self._p_param_gen(name_func, p["prompt"])
            param = self._generate(pr_param, category="params")
            _result_p['prompt'] = p['prompt']
            _result_p['name'] = name_func
            _result_p['parameters'] = param

            self._result.append(_result_p)

        return self._result
