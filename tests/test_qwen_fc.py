import json

from tooltrust.bfcl_vendor.qwen_fc import DEFAULT_SYSTEM, format_prompt, parse_response
from tooltrust.repro import build_cases


def test_prompt_layout_matches_authors_handler():
    case = build_cases("endorsementLine", rows=[400])[0]
    funcs = case["function"]
    p = format_prompt(case["question"][0], funcs)
    assert p.startswith("<|im_start|>system\n" + DEFAULT_SYSTEM + "\n\n# Tools\n")
    for f in funcs:  # raw BFCL docs, indent=4, one per block
        assert f"\n{json.dumps(f, indent=4)}\n" in p
    assert '"type": "dict"' in p  # BFCL types are NOT converted to OpenAI types in this path
    assert p.endswith("<|im_end|>\n<|im_start|>assistant\n")
    assert p.count("<|im_start|>user\n") == 1


def test_parse_json_and_python_literal_tool_calls():
    text = ('<tool_call>\n{"name": "f1", "arguments": {"a": 1}}\n</tool_call>\n'
            "<tool_call>\n{'name': 'f2', 'arguments': {'b': 'x'}}\n</tool_call>\n"
            "<tool_call>\n{'name': 'f3', 'arguments': {'d': my_data}}\n</tool_call>")
    calls, bad = parse_response(text)
    assert calls == [{"f1": {"a": 1}}, {"f2": {"b": "x"}}] and bad == 1
    assert parse_response("plain answer, no tool") == ([], 0)
