import json
import sys
from typing import Any, Literal
from pprint import pprint
from pydantic import BaseModel, ValidationError


class PromptValidator(BaseModel):
    key: str
    value: str


class TypeValidator(BaseModel):
    name: Literal['type'] = 'type'
    type: Literal["number", "string", "bool", "null", "integer"]


class DefinitionValidator(BaseModel):
    name: str
    description: str
    parameters: dict[str, dict[str, str]]
    return_value: dict[str, str]


class ParseError(Exception):
    def __init__(self, *args: object) -> None:
        super().__init__(*args)


class Parser:
    def __init__(self, calling: str, definition: str) -> None:
        self._calling = calling
        self._definition = definition


    def parse(self):
        parsed_prompt = self._parse_prompt()
        parsed_definition = self._parse_definition()

        # pprint(parsed_prompt)
        # pprint(parsed_definition)

    def _parse_prompt(self) -> dict[str, str]:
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

    def _parse_definition(self) -> dict[str, str]:
        with open(self._definition, 'r') as d:
            self._definition = json.load(d)
        for data in self._definition:
            if len(data) != 4:
                raise ParseError("json definition element must be 4")
            if set(["name", "description", "parameters", "returns"]) != set(data.keys()):
                raise ParseError("key must found or too many key")
            try:
                DefinitionValidator(
                    name = data["name"],
                    description = data["description"],
                    parameters = data['parameters'],
                    return_value = data['returns']
                    )
            except ValidationError as e:
                raise ParseError(f"not valid format '{data}': {e}") from e

            try:
                TypeValidator(**data['returns'])
            except ValidationError:
                raise ParseError(f"error on type {data['returns']}")

            for name, param in data['parameters'].items():
                if len(param) != 1:
                    raise ParseError(f"invalid lenght of param '{name}:{param}'")
                try:
                    TypeValidator(**param)
                except ValidationError as e:
                    raise ParseError(f"error on parameter '{name}': {e}") from e

            # print(type(data['parameters']))
        return self._definition
