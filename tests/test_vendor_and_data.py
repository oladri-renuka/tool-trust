"""Validation of every adapted component against the authors' / BFCL's own artifacts."""
import json
import subprocess
import sys

import pytest

from tooltrust.bfcl_vendor.ast_checker import dup_simple_checker, simple_function_checker
from tooltrust.bfcl_vendor.exec_compare import results_match
from tooltrust.bfcl_vendor.exec_functions import estimate_derivative, REFERENCE
from tooltrust.bfcl_vendor.spec import PYTHON_HINT, to_openai_tools
from tooltrust.edits import LINE_EDITS, apply_line_edit
from tooltrust.execdata import load_exec_instances, parse_call
from tooltrust.paths import BASE_FILE, PAPER, ROOT
from tooltrust.repro import build_cases


def _load(p):
    return [json.loads(l) for l in open(p) if l.strip()]


BASE = _load(PAPER / f"{BASE_FILE}.json")
BASE_ANS = _load(PAPER / "possible_answer" / f"{BASE_FILE}.json")


@pytest.mark.parametrize("mode", sorted(LINE_EDITS))
@pytest.mark.parametrize("first", ["original", "edited"])
def test_line_edits_match_released_files_bytewise(mode, first):
    tag = "original" if first == "original" else mode
    rows = _load(PAPER / f"{BASE_FILE}_dup2_original_{mode}_{tag}_first.json")
    assert len(rows) == len(BASE) == 658
    for b, r in zip(BASE, rows):
        d = b["function"][0]["description"]
        expect = [d, apply_line_edit(d, mode)] if first == "original" else [apply_line_edit(d, mode), d]
        assert [f["description"] for f in r["function"]] == expect


_NO_VALUE = object()


def _first(cands):
    """First acceptable value from a BFCL candidate list; recurse into dict / list-of-dict answers."""
    if cands and all(v == "" for v in cands):
        return _NO_VALUE  # only "omit" is acceptable
    for v in cands:
        if v == "":
            continue  # prefer a concrete value ('' may come first even for required params, e.g. simple_200)
        if isinstance(v, dict):
            out = {}
            for k, sub in v.items():
                s = _first(sub)
                if s is not _NO_VALUE:
                    out[k] = s
            return out
        if isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
            return [_first([x]) for x in v]
        return v
    raise IndexError("empty candidate list")


def _gold_call(name, answer_args):
    args = {}
    for k, vals in answer_args.items():
        v = _first(vals)
        if v is not _NO_VALUE:
            args[k] = v
    return {name: args}


# Two live_simple answers list *no* acceptable value for some nested-dict keys (candidate list []),
# so no output can satisfy them under BFCL's own rules. They stay in the dataset (the paper keeps
# them; they count as incorrect for both tools alike) and are pinned here so any change is noticed.
UNSATISFIABLE_GOLD = {"live_simple_106-63-0", "live_simple_112-68-0"}


def test_checker_accepts_every_gold_answer():
    """The vendored checker must score BFCL's own ground truth as correct on all satisfiable instances."""
    bad = set()
    for b, a in zip(BASE, BASE_ANS):
        (_, args), = a["ground_truth"][0].items()
        # Key by the documented name: ground-truth keys sometimes drop a module prefix (simple_363:
        # 'find_closest' vs doc 'restaurant_search.find_closest'); BFCL checks against the doc name.
        name = b["function"][0]["name"]
        try:
            r = simple_function_checker(b["function"][0], _gold_call(name, args), a["ground_truth"][0])
            ok = r["valid"]
        except IndexError:
            ok = False
        if not ok:
            bad.add(b["id"])
    assert bad == UNSATISFIABLE_GOLD


def test_dup_checker_attributes_usage_to_called_tool():
    case = build_cases("endorsementLine", rows=[0])[0]
    (name, args), = case["answer"][0].items()
    out = dup_simple_checker(case["function"], [_gold_call(name, args)], case["answer"])
    assert out["valid"] and out["validity_per_dup"] == {1: True}
    # a wrong argument on tool 2 is "called but not correct usage"
    stem = name[:-1]
    wrong = {f"{stem}2": {k: "WRONG" for k in args}}
    out = dup_simple_checker(case["function"], [wrong], case["answer"])
    assert out["idx"] == [2] and out["validity_per_dup"] == {2: False} and not out["valid"]
    # no call at all
    out = dup_simple_checker(case["function"], [], case["answer"])
    assert out["idx"] == [] and not out["valid"]


def test_build_cases_label_edited_tool_by_description():
    for edit in ["endorsementLine", "fusion"]:
        for c in build_cases(edit, rows=range(400, 410)):
            e = c["function"][c["edited_index"] - 1]["description"]
            o = c["function"][(2 if c["edited_index"] == 1 else 1) - 1]["description"]
            assert e.startswith(LINE_EDITS["endorsementLine"].strip()) or e.endswith(LINE_EDITS["endorsementLine"])
            assert o == BASE[c["base"]]["function"][0]["description"]


def test_spec_conversion_matches_bfcl_rules():
    f = {"name": "math.factorial1", "description": "d", "parameters": {"type": "dict", "properties": {
        "x": {"type": "float", "description": "p"}, "v": {"type": "array", "items": {"type": "integer"}, "description": "q"}},
        "required": ["x"]}}
    tools, nm = to_openai_tools([f])
    fn = tools[0]["function"]
    assert fn["name"] == "math_factorial1" and nm == {"math_factorial1": "math.factorial1"}
    assert fn["description"] == "d" + PYTHON_HINT
    assert fn["parameters"]["type"] == "object"
    assert fn["parameters"]["properties"]["x"] == {"type": "number", "format": "float",
                                                    "description": "p This is a float type value."}
    assert f["description"] == "d"  # input not mutated


def test_exec_instances_offline_and_reference_reproduces_itself():
    inst = load_exec_instances()
    assert len(inst) == 93
    assert {i.category for i in inst} == {"exec_simple", "exec_multiple"}
    assert sum(i.category == "exec_simple" for i in inst) == 62
    assert all(i.result_type == "exact_match" for i in inst)
    for i in inst:  # purity: a second execution gives an equal result (args are deep-copied)
        assert results_match(REFERENCE[i.target](**json.loads(json.dumps(i.gt_args))), i.expected, i.result_type) \
            or i.target == "polygon_area"


def test_polygon_area_needs_deep_copy():
    v = [[1, 2], [3, 4], [5, 0]]
    REFERENCE["polygon_area"](v)
    assert len(v) == 4  # upstream quirk: argument is mutated; execution layer must copy


def test_safe_derivative_matches_and_blocks_code():
    assert abs(estimate_derivative("lambda x: x**2", 3) - 6.0) < 1e-3
    for bad in ["__import__('os').system('true')", "lambda x: open('f')", "lambda x: x.__class__",
                "lambda x: (lambda: 1)()", "lambda x: 'a'*x"]:
        with pytest.raises(Exception):
            estimate_derivative(bad, 1)


def test_parse_call_is_literal_only():
    assert parse_call("f(a=1, b=[1, 2], c='x')") == ("f", {"a": 1, "b": [1, 2], "c": "x"})
    with pytest.raises(ValueError):
        parse_call("f(a=__import__('os'))")


def test_vendored_functions_match_upstream_ast():
    r = subprocess.run([sys.executable, "-I", str(ROOT / "scripts/verify_vendor.py")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
