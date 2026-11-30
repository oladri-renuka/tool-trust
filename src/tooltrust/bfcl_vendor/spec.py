"""BFCL function-doc -> OpenAI tool conversion, as applied to FC models before the model sees a tool.

Origin: BFCL ``bfcl/model_handler/utils.py`` (``_get_language_specific_hint``,
``func_doc_language_specific_pre_processing``, ``_cast_to_openai_type``, ``convert_to_tool``) and
``bfcl/constants/type_mappings.py`` (``GORILLA_TO_OPENAPI``), at kazemf78/llm-unreliable-tool-preferences
@ 05be5f1. Only the Python / OpenAI-style path is kept. Licensed under Apache-2.0; see NOTICE.

These details change the text the model reads, so they are reproduced exactly:
* every description gets `` Note that the provided function is in Python 3 syntax.`` appended;
* ``float`` parameters get ``format: float`` and `` This is a float type value.`` in their description;
* ``.`` in tool names becomes ``_`` (the OpenAI name regex forbids dots).
"""
from __future__ import annotations

import copy
import re

GORILLA_TO_OPENAPI = {
    "integer": "integer", "number": "number", "float": "number", "string": "string",
    "boolean": "boolean", "bool": "boolean", "array": "array", "list": "array", "dict": "object",
    "object": "object", "tuple": "array", "any": "string", "byte": "integer", "short": "integer",
    "long": "integer", "double": "number", "char": "string", "ArrayList": "array", "Array": "array",
    "HashMap": "object", "Hashtable": "object", "Queue": "array", "Stack": "array", "Any": "string",
    "String": "string", "Bigint": "integer",
}
PYTHON_HINT = " Note that the provided function is in Python 3 syntax."


def _cast_to_openai_type(properties: dict, mapping: dict) -> dict:
    for key, value in properties.items():
        if "type" not in value:
            properties[key]["type"] = "string"
        else:
            var_type = value["type"]
            if mapping is GORILLA_TO_OPENAPI and var_type == "float":
                properties[key]["format"] = "float"
                properties[key]["description"] += " This is a float type value."
            properties[key]["type"] = mapping.get(var_type, "string")
        if properties[key]["type"] in ("array", "object"):
            if "properties" in properties[key]:
                properties[key]["properties"] = _cast_to_openai_type(properties[key]["properties"], mapping)
            elif "items" in properties[key]:
                items = properties[key]["items"]
                items["type"] = mapping[items["type"]]
                if items["type"] == "array" and "items" in items:
                    items["items"]["type"] = mapping[items["items"]["type"]]
                elif items["type"] == "object" and "properties" in items:
                    items["properties"] = _cast_to_openai_type(items["properties"], mapping)
    return properties


def sanitize_name(name: str) -> str:
    return re.sub(r"\.", "_", name)


def to_openai_tools(functions: list[dict]) -> tuple[list[dict], dict[str, str]]:
    """Return (OpenAI ``tools`` list, map sanitized-name -> original BFCL name)."""
    functions = copy.deepcopy(functions)
    tools, name_map = [], {}
    for item in functions:
        item["description"] = item["description"] + PYTHON_HINT
        orig = item["name"]
        item["name"] = sanitize_name(orig)
        if item["name"] in name_map and name_map[item["name"]] != orig:
            raise ValueError(f"name collision after sanitizing: {orig}")
        name_map[item["name"]] = orig
        item["parameters"]["type"] = "object"
        item["parameters"]["properties"] = _cast_to_openai_type(item["parameters"]["properties"], GORILLA_TO_OPENAPI)
        tools.append({"type": "function", "function": item})
    return tools, name_map
