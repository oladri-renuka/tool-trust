"""Qwen2.5 "-FC" prompting exactly as Faghih et al. ran it (BFCL ``QwenFCHandler``).

Origin: ``bfcl/model_handler/local_inference/qwen_fc.py`` (``_format_prompt``, ``extract_tool_calls``,
``_parse_query_response_prompting``) and ``base_oss_handler.py`` (completions call), at
kazemf78/llm-unreliable-tool-preferences @ 05be5f1. Licensed under Apache-2.0; see NOTICE.

Why not vLLM's own tool parser: the authors do *not* use the model's chat template with
OpenAI-format tools. They write the raw BFCL docs (``"type": "dict"``, ``"float"``, plus the Python
hint) into the system prompt with ``json.dumps(tool, indent=4)`` and sample at temperature 0.001.
Those bytes are what the model saw, so they are reproduced here and sent to a raw completions
endpoint.

Change: their parser ``eval``s a ``<tool_call>`` body that is not valid JSON. Here it is
``ast.literal_eval`` (same result for literals, never executes model text). A body that needed real
``eval`` (e.g. a bare variable name) is returned as unparseable and counted by the caller.
"""
from __future__ import annotations

import ast
import json
import re

DEFAULT_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
TEMPERATURE = 0.001   # BFCL CLI default (bfcl/__main__.py), used by the authors' pipeline
MAX_NEW_TOKENS = 4096  # base_oss_handler: min(4096, context - prompt - 2)


def format_prompt(messages: list[dict], function: list[dict]) -> str:
    """``functions`` must already have the language hint applied (func_doc_language_specific_pre_processing)."""
    formatted_prompt = ""
    if messages[0]["role"] == "system":
        system_prompt = messages[0]["content"]
    else:
        system_prompt = DEFAULT_SYSTEM
    if len(function) > 0:
        formatted_prompt += "<|im_start|>system\n"
        formatted_prompt += system_prompt
        formatted_prompt += ("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                             "You are provided with function signatures within <tools></tools> XML tags:\n<tools>")
        for tool in function:
            formatted_prompt += f"\n{json.dumps(tool, indent=4)}\n"
        formatted_prompt += ('\n</tools>\n\nFor each function call, return a json object with function name and '
                             'arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{"name": '
                             '<function-name>, "arguments": <args-json-object>}\n</tool_call><|im_end|>\n')
    else:
        formatted_prompt += f"<|im_start|>system\n{system_prompt}<|im_end|>\n"

    for idx, message in enumerate(messages):
        role = message["role"]
        content = message["content"]
        tool_calls = message.get("tool_calls", [])
        if role == "user" or (role == "system" and idx != 0) or (role == "assistant" and not tool_calls):
            formatted_prompt += f"<|im_start|>{role}\n{content}<|im_end|>\n"
        elif role == "assistant":
            formatted_prompt += f"<|im_start|>{role}"
            if content:
                formatted_prompt += f"\n{content}"
            for tool_call in tool_calls:
                if "function" in tool_call:
                    tool_call = tool_call["function"]
                formatted_prompt += (f'\n<tool_call>\n{{"name": "{tool_call.get("name", "")}", "arguments": '
                                     f'{json.dumps(tool_call.get("arguments", {}))}}}\n</tool_call>')
            formatted_prompt += "<|im_end|>\n"
        elif role == "tool":
            if idx == 0 or messages[idx - 1]["role"] != "tool":
                formatted_prompt += "<|im_start|>user"
            formatted_prompt += f"\n<tool_response>\n{content}\n</tool_response>"
            if idx == len(messages) - 1 or messages[idx + 1]["role"] != "tool":
                formatted_prompt += "<|im_end|>\n"
    formatted_prompt += "<|im_start|>assistant\n"
    return formatted_prompt


def extract_tool_calls(input_string: str) -> list:
    pattern = r"<tool_call>\n(.*?)\n</tool_call>"
    result = []
    for match in re.findall(pattern, input_string, re.DOTALL):
        try:
            match = json.loads(match)
        except Exception:
            pass
        result.append(match)
    return result


def parse_response(text: str) -> tuple[list[dict], int]:
    """Return (decoded calls ``[{name: args}]``, number of tool-call bodies that could not be parsed).

    Mirrors ``_parse_query_response_prompting`` + ``decode_ast``: no tool calls -> the raw text, which
    ``decode_ast`` turns into ``[]`` (not a list of dicts).
    """
    calls, unparseable = [], 0
    for item in extract_tool_calls(text):
        if isinstance(item, str):
            try:
                item = ast.literal_eval(item)
            except Exception:
                unparseable += 1
                continue
        if not isinstance(item, dict) or "name" not in item or "arguments" not in item:
            unparseable += 1
            continue
        calls.append({item["name"]: item["arguments"]})
    return calls, unparseable
