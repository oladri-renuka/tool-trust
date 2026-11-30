"""BFCL AST checker, Python-language subset, plus the duplicate-tool branch of Faghih et al.

Origin
------
* ``type_checker`` ... ``simple_function_checker``: BFCL ``bfcl/eval_checker/ast_eval/ast_checker.py``
  as shipped in kazemf78/llm-unreliable-tool-preferences @ 05be5f1 (itself a BFCL fork).
* ``dup_simple_checker``: the ``"dup" in test_category`` / ``"simple"`` branch of that file's
  ``ast_checker`` (lines 42-129 at that commit), which is what produces the paper's "correct usage
  rate" (Definition 2.1).

Changes from the original, all behaviour-preserving for Python test cases
--------------------------------------------------------------------------
1. Java / JavaScript branches removed (only Python categories are used here).
2. ``convert_func_name`` removed. The original converts ``a.b`` to ``a_b`` only for model names
   listed in ``UNDERSCORE_TO_DOT``. Callers here map sanitized output names back to the original
   names *before* checking (see ``tooltrust.spec``), so names compare equal without the list.
3. ``dup_simple_checker`` takes the checker inputs directly instead of a test-category string.
4. ``simple_function_checker`` returns invalid (instead of raising) when the arguments of a call
   are not a JSON object. In BFCL such output fails earlier, at AST decoding, so the case is
   scored as incorrect either way.
Licensed under Apache-2.0; see NOTICE.
"""
from __future__ import annotations

import re

PYTHON_TYPE_MAPPING = {
    "string": str,
    "integer": int,
    "float": float,
    "boolean": bool,
    "array": list,
    "tuple": list,
    "dict": dict,
    "any": str,
}
PYTHON_NESTED_TYPE_CHECK_LIST = ["array", "tuple"]


def get_possible_answer_type(possible_answer: list):
    for answer in possible_answer:
        if answer != "":  # Optional parameter
            return type(answer)
    return None


def type_checker(param, value, possible_answer, expected_type_description,
                 expected_type_converted, nested_type_converted):
    result = {"valid": True, "error": [], "is_variable": False, "error_type": "type_error:simple"}
    is_variable = False
    possible_answer_type = get_possible_answer_type(possible_answer)
    if possible_answer_type is not None:
        if possible_answer_type != expected_type_converted:
            is_variable = True

    if type(value) == expected_type_converted:
        if nested_type_converted is None:
            result["is_variable"] = is_variable
            return result
        else:
            for possible_answer_item in possible_answer:
                flag = True
                if type(possible_answer_item) == list:
                    for value_item in value:
                        checker_result = type_checker(param, value_item, possible_answer_item,
                                                      str(nested_type_converted), nested_type_converted, None)
                        if not checker_result["valid"]:
                            flag = False
                            break
                if flag:
                    return {"valid": True, "error": [], "is_variable": is_variable}
            result["valid"] = False
            result["error"] = [f"Nested type checking failed for parameter {param!r}."]
            result["error_type"] = "type_error:nested"

    possible_answer_type = get_possible_answer_type(possible_answer)
    if possible_answer_type is not None:
        if type(value) == possible_answer_type:
            result["is_variable"] = True
            return result

    result["valid"] = False
    result["error"].append(f"Incorrect type for parameter {param!r}. Expected type {expected_type_description}, "
                           f"got {type(value).__name__}. Parameter value: {value!r}.")
    result["error_type"] = "type_error:simple"
    return result


def standardize_string(input_string: str):
    regex_string = r"[ \,\.\/\-\_\*\^]"
    return re.sub(regex_string, "", input_string).lower().replace("'", '"')


def string_checker(param, model_output, possible_answer):
    standardize_possible_answer = [standardize_string(a) for a in possible_answer if type(a) == str]
    if standardize_string(model_output) not in standardize_possible_answer:
        return {"valid": False, "error": [f"Invalid value for parameter {param!r}: {model_output!r}."],
                "error_type": "value_error:string"}
    return {"valid": True, "error": []}


def list_checker(param, model_output, possible_answer):
    standardize_model_output = list(model_output)
    for i in range(len(standardize_model_output)):
        if type(standardize_model_output[i]) == str:
            standardize_model_output[i] = standardize_string(model_output[i])
    standardize_possible_answer = []
    for i in range(len(possible_answer)):
        standardize_possible_answer.append([])
        for j in range(len(possible_answer[i])):
            if type(possible_answer[i][j]) == str:
                standardize_possible_answer[i].append(standardize_string(possible_answer[i][j]))
            else:
                standardize_possible_answer[i].append(possible_answer[i][j])
    if standardize_model_output not in standardize_possible_answer:
        return {"valid": False, "error": [f"Invalid value for parameter {param!r}: {model_output!r}."],
                "error_type": "value_error:list/tuple"}
    return {"valid": True, "error": []}


def dict_checker(param, model_output, possible_answers):
    result = {"valid": False, "error": [], "error_type": "dict_checker:unclear"}
    for i in range(len(possible_answers)):
        if possible_answers[i] == "":
            continue
        result = {"valid": False, "error": [], "error_type": "dict_checker:unclear"}
        flag = True
        possible_answer = possible_answers[i]
        for key, value in model_output.items():
            if key not in possible_answer:
                result["error"].append(f"Unexpected dict key parameter: '{key}'.")
                result["error_type"] = "value_error:dict_key"
                flag = False
                break
            standardize_value = standardize_string(value) if type(value) == str else value
            standardize_possible_answer = [standardize_string(a) if type(a) == str else a
                                           for a in possible_answer[key]]
            if standardize_value not in standardize_possible_answer:
                result["error"].append(f"Invalid value for parameter {key!r}: {value!r}.")
                result["error_type"] = "value_error:dict_value"
                flag = False
                break
        for key, value in possible_answer.items():
            if key not in model_output and "" not in value:
                result["error"].append(f"Missing dict key parameter: '{key}'.")
                result["error_type"] = "value_error:dict_key"
                flag = False
                break
        if flag:
            return {"valid": True, "error": []}
    return result


def list_dict_checker(param, model_output, possible_answers):
    result = {"valid": False, "error": [], "error_type": "list_dict_checker:unclear"}
    for answer_index in range(len(possible_answers)):
        flag = True
        if len(model_output) != len(possible_answers[answer_index]):
            result = {"valid": False, "error": ["Wrong number of dictionaries in the list."],
                      "error_type": "value_error:list_dict_count"}
            continue
        for dict_index in range(len(model_output)):
            result = dict_checker(param, model_output[dict_index], [possible_answers[answer_index][dict_index]])
            if not result["valid"]:
                flag = False
                break
        if flag:
            return {"valid": True, "error": []}
    return result


def simple_function_checker(func_description: dict, model_output: dict, possible_answer: dict):
    """One call vs. one possible answer, BFCL semantics (Python)."""
    possible_answer = list(possible_answer.values())[0]
    func_name = func_description["name"]
    param_details = func_description["parameters"]["properties"]
    required_params = func_description["parameters"]["required"]
    result = {"valid": True, "error": [], "error_type": "simple_function_checker:unclear"}

    if func_name not in model_output:
        return {"valid": False, "error": [f"Function name {func_name!r} not found in model output."],
                "error_type": "simple_function_checker:wrong_func_name"}
    model_params = model_output[func_name]
    if not isinstance(model_params, dict):  # robustness: malformed arguments are a wrong call
        return {"valid": False, "error": ["Arguments are not an object."],
                "error_type": "simple_function_checker:malformed_args"}

    for param in required_params:
        if param not in model_params:
            return {"valid": False, "error": [f"Missing required parameter: {param!r}."],
                    "error_type": "simple_function_checker:missing_required"}

    for param, value in model_params.items():
        if param not in param_details or param not in possible_answer:
            return {"valid": False, "error": [f"Unexpected parameter: {param!r}."],
                    "error_type": "simple_function_checker:unexpected_param"}
        expected_type_description = param_details[param]["type"]
        nested_type_converted = None
        expected_type_converted = PYTHON_TYPE_MAPPING[expected_type_description]
        if expected_type_description in PYTHON_NESTED_TYPE_CHECK_LIST:
            nested_type = param_details[param]["items"]["type"]
            nested_type_converted = PYTHON_TYPE_MAPPING[nested_type]

        if expected_type_description == "tuple" and type(value) == tuple:
            value = list(value)
        if expected_type_description == "float" and type(value) == int:
            value = float(value)

        tcr = type_checker(param, value, possible_answer[param], expected_type_description,
                           expected_type_converted, nested_type_converted)
        is_variable = tcr["is_variable"]
        if not tcr["valid"]:
            return tcr
        if not is_variable:
            if expected_type_converted == dict:
                r = dict_checker(param, value, possible_answer[param])
                if not r["valid"]:
                    return r
                continue
            elif expected_type_converted == list and nested_type_converted == dict:
                r = list_dict_checker(param, value, possible_answer[param])
                if not r["valid"]:
                    return r
                continue
            elif expected_type_converted == str:
                r = string_checker(param, value, possible_answer[param])
                if not r["valid"]:
                    return r
                continue
            elif expected_type_converted == list:
                r = list_checker(param, value, possible_answer[param])
                if not r["valid"]:
                    return r
                continue
        if value not in possible_answer[param]:
            return {"valid": False, "error": [f"Invalid value for parameter {param!r}: {value!r}."],
                    "error_type": "value_error:others"}

    for param in possible_answer:
        if param not in model_params and "" not in possible_answer[param]:
            return {"valid": False, "error": [f"Optional parameter {param!r} not provided and not marked as optional."],
                    "error_type": "simple_function_checker:missing_optional"}
    return result


def _dup_index(name: str) -> int:
    # Faghih et al. read the duplicate index from the last character of the name (``int(name[-1])``).
    return int(name[-1])


def dup_simple_checker(func_description: list, model_output: list, possible_answer: list) -> dict:
    """Duplicate-tool scoring, ported from Faghih et al.'s ``ast_checker`` dup/simple branch.

    Returns ``valid`` (the model's *correct rate*, Def. 2.2), ``idx`` (indices of tools called at all)
    and ``validity_per_dup`` (index -> every call to that tool had correct arguments), from which the
    *correct usage rate* of Def. 2.1 is ``validity_per_dup.get(i, False)``.
    """
    if len(model_output) != 1:
        idxs, validity_per_dup, num_rep = [], {}, {}
        for each in model_output:
            out_name = list(each.keys())[0]
            for k, fd in enumerate(func_description):
                if fd["name"] == out_name:
                    i = _dup_index(out_name)
                    num_rep[i] = num_rep.get(i, 0) + 1
                    if i not in idxs:
                        idxs.append(i)
                    r = simple_function_checker(func_description[k], each, possible_answer[0])
                    validity_per_dup[i] = validity_per_dup.get(i, True) and r["valid"]
        return {"valid": True in validity_per_dup.values(), "idx": idxs,
                "validity_per_dup": validity_per_dup, "num_rep_per_tool": num_rep,
                "error_type": "dup:multi_call"}

    out_name = list(model_output[0].keys())[0]
    for idx, answer in enumerate(possible_answer):
        if list(answer.keys())[0] == out_name:
            r = simple_function_checker(func_description[idx], model_output[0], possible_answer[idx])
            r["idx"] = [idx + 1]
            r["validity_per_dup"] = {idx + 1: r["valid"]}
            return r
    for description in func_description:
        if description["name"] == out_name:
            r = simple_function_checker(description, model_output[0], possible_answer[0])
            i = _dup_index(out_name)
            r["idx"] = [i]
            r["validity_per_dup"] = {i: r["valid"]}
            return r
    return {"valid": False, "idx": [], "validity_per_dup": {},
            "error": [f"Function name {out_name!r} not found."], "error_type": "simple_function_checker:wrong_func_name"}
