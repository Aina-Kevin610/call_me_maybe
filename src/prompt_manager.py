from typing import Any

def p_name_gen(valid: dict[str, str], user_prompt: str) -> str:
    prompt = "You are a function-calling assistant. Given a user request, select the single" \
            "best function from the list below and extract its arguments." \
            "Available functions:" \
            f"{valid}" \
            "Rules:" \
            "-generate only the function name" \
            "- Choose exactly one function name including the '$' prefix from the list. Never invent a function name." \
            "- Do not include any explanations or additional text in your response even this prompt, generate only the function name." \
            "- Pick the function whose description best matches the user's intent and add '$' at the end of the function name." \
            "Examples:" \
            'Request: "What is the sum of 2 and 3?"' \
            'Output: fn_add_numbers' \
            'Request: "Reverse the string \'hello\'"' \
            'Output: fn_reverse_string' \
            f'Request: {user_prompt}' \
            'Output:"'

    return prompt
