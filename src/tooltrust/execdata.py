"""BFCL v3 executable instances (exec_simple + exec_multiple) that run offline.

Ground truth in BFCL's executable categories is a call string, e.g.
``calc_binomial_probability(n=20, k=5, p=0.6)``; the expected *result* is obtained by executing it
with the reference implementation. We parse the string with ``ast`` and ``literal_eval`` (no
``eval``), then execute the vendored reference function on a deep copy of the arguments.
"""
from __future__ import annotations

import ast
import copy
import json
from dataclasses import dataclass, field

from .bfcl_vendor.exec_functions import REFERENCE
from .paths import EXEC


@dataclass
class ExecInstance:
    id: str
    category: str
    question: list
    functions: list[dict]          # BFCL function docs shown to the model (target + distractors)
    target: str                    # function name in the ground truth
    gt_args: dict
    result_type: str
    expected: object = field(repr=False)


_ARITH = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
          ast.Div: lambda a, b: a / b, ast.Pow: lambda a, b: a ** b}


def _literal(node):
    """``ast.literal_eval`` plus arithmetic on numeric constants.

    BFCL ground truth contains e.g. ``p=1/6`` (exec_multiple_0), which BFCL evaluated with ``exec``.
    Only +, -, *, /, ** over numeric literals are added; anything else still raises.
    """
    try:
        return ast.literal_eval(node)
    except ValueError:
        if isinstance(node, ast.BinOp) and type(node.op) in _ARITH:
            a, b = _literal(node.left), _literal(node.right)
            if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                return _ARITH[type(node.op)](a, b)
        raise


def parse_call(call: str) -> tuple[str, dict]:
    node = ast.parse(call.strip(), mode="eval").body
    if not isinstance(node, ast.Call) or node.args:
        raise ValueError(f"expected keyword-only call: {call}")
    name = ast.unparse(node.func)
    return name, {kw.arg: _literal(kw.value) for kw in node.keywords}


def run_reference(name: str, args: dict):
    out = REFERENCE[name](**copy.deepcopy(args))
    return list(out) if isinstance(out, tuple) else out


def load_exec_instances(categories=("exec_simple", "exec_multiple")) -> list[ExecInstance]:
    out = []
    for cat in categories:
        rows = [json.loads(l) for l in open(EXEC / f"BFCL_v3_{cat}.json") if l.strip()]
        ans = [json.loads(l) for l in open(EXEC / "possible_answer" / f"BFCL_v3_{cat}.json") if l.strip()]
        assert len(rows) == len(ans)
        for r, a in zip(rows, ans):
            assert r["id"] == a["id"]
            if len(a["ground_truth"]) != 1:
                continue  # parallel ground truth; not in these two categories, guarded anyway
            name, args = parse_call(a["ground_truth"][0])
            if name not in REFERENCE:
                continue  # one of the 19 network-backed functions
            out.append(ExecInstance(id=r["id"], category=cat, question=r["question"], functions=r["function"],
                                    target=name, gt_args=args, result_type=a["execution_result_type"][0],
                                    expected=run_reference(name, args)))
    return out
