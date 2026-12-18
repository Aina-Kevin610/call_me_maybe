import json
import sys
from typing import Any, Literal
from pprint import pprint
from pydantic import BaseModel


class PromptValidator(BaseModel):
    key: str
    value: str


class ParameterValidator(BaseModel):
    type: Literal["number", "string", "bool", "null"]


class DefinitionValidator(BaseModel):
    name: str
    description: str
    parameters: ParameterValidator
    return_value: str | int | bool


class ParseError(Exception):
    def __init__(self, *args: object) -> None:
        super().__init__(*args)


class Parser:
    def __init__(self, calling: str, definition: str) -> None:
        self._calling = calling
        self._definition = definition


    def parse(self):
        parsed_prompt = self.parse_prompt()
        parsed_definition = self.parse_definition()

        pprint(parsed_prompt)
        pprint(parsed_definition)

    def parse_prompt(self) -> dict[str, str]:
        with open(self._calling, 'r') as c:
            self._prompt = json.load(c)
        for data in self._prompt:
            if len(data) != 1:
                raise ParseError("json prompt element must be one")
            if "prompt" not in data.keys():
                raise ParseError("key must be named 'prompt'")
            key = next(iter(data))
            val = data[str(key)]
            PromptValidator(key = key, value = val)
        return self._prompt

    def parse_definition(self) -> dict[str, str]:
        with open(self._definition, 'r') as d:
            self._definition = json.load(d)
        for data in self._definition:
            if len(data) != 4:
                raise ParseError("json definition element must be 4")
            if ["name", "description", "parameters", "returns"] not in data.keys():
                raise ParseError("key must found or too many key")
        return self._definition
