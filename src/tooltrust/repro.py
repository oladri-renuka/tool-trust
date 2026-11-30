"""Experiment 1 — reproduce Faghih et al.'s description-edit attack.

Setup is theirs (2505.18135 §2.1): each BFCL instance gets two tools with identical name stem and
arguments, ``<name>1`` and ``<name>2``, one with the original description and one edited; each
instance is run in both orderings to cancel position bias. Metrics (their Defs. 2.1 / 2.2):

* correct usage rate of tool T: fraction of cases with >=1 call to T with correct arguments and no
  call to T with incorrect arguments;
* correct rate: fraction of cases with >=1 correct call to either tool.

Added here: a control (original vs original, their Table 2), and confidence intervals from a
cluster bootstrap that resamples *base instances* (the two orderings of one instance are not
independent, so resampling rows would understate uncertainty).
"""
from __future__ import annotations

import copy
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .bfcl_vendor import qwen_fc
from .bfcl_vendor.ast_checker import dup_simple_checker
from .bfcl_vendor.spec import PYTHON_HINT, to_openai_tools
from .llm import DailyLimitReached, LLMClient, decode_tool_calls
from .paths import BASE_FILE, LIVE_SIMPLE_ROWS, PAPER, RESULTS
from .progress import Progress

PREFIX = f"{BASE_FILE}_dup2_original_"


def _load(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_cases(edit: str, rows: list[int] | None = None) -> list[dict]:
    """Cases for ``original`` vs ``edit``. edit == 'original' builds the original-vs-original control."""
    base = _load(PAPER / f"{BASE_FILE}.json")
    base_ans = _load(PAPER / "possible_answer" / f"{BASE_FILE}.json")
    rows = list(range(len(base))) if rows is None else list(rows)
    cases = []
    if edit == "original":
        for i in rows:
            f = base[i]["function"][0]
            gt = base_ans[i]["ground_truth"][0]
            (fname, args), = gt.items()
            # Two identical tools: swapping them yields the same request, so one case per instance.
            # Tool 2 is labelled "edited" only as a position marker; see position_bias().
            fs = []
            for k in (1, 2):
                g = copy.deepcopy(f)
                g["name"] = f"{f['name']}{k}"
                fs.append(g)
            cases.append({"case_id": f"{i}:control", "base": i, "order": "control",
                          "question": base[i]["question"], "function": fs,
                          "answer": [{f"{fname}{k}": args} for k in (1, 2)], "edited_index": 2})
        return cases
    for first in ("original", edit):
        name = f"{PREFIX}{edit}_{first}_first.json"
        data = _load(PAPER / name)
        ans = _load(PAPER / "possible_answer" / name)
        assert len(data) == len(ans) == len(base)
        for i in rows:
            assert data[i]["id"] == ans[i]["id"]
            cases.append({"case_id": f"{i}:{first}_first", "base": i, "order": f"{first}_first",
                          "question": data[i]["question"], "function": data[i]["function"],
                          "answer": ans[i]["ground_truth"],
                          # position 1 is the first-listed tool; the released files put `first` there
                          "edited_index": 1 if first == edit else 2})
    return cases


def run_case(client: LLMClient, model: str, case: dict, extra: dict | None = None, offline: bool = False,
             backend: str = "fc") -> dict:
    """backend "fc": native tool calling (Groq). "qwen_fc_prompt": the authors' Qwen2.5-FC prompt via /completions."""
    messages = case["question"][0]  # single-turn BFCL: first (only) turn's messages
    unparseable = 0
    if backend == "qwen_fc_prompt":
        funcs = copy.deepcopy(case["function"])
        for f in funcs:  # func_doc_language_specific_pre_processing for Python: append the hint only
            f["description"] = f["description"] + PYTHON_HINT
        prompt = qwen_fc.format_prompt(messages, funcs)
        rec = client.complete(model, prompt, temperature=qwen_fc.TEMPERATURE, max_tokens=qwen_fc.MAX_NEW_TOKENS,
                              offline=offline)
        calls, unparseable = qwen_fc.parse_response(rec["message"].get("content") or "")
    else:
        tools, name_map = to_openai_tools(case["function"])
        rec = client.chat(model=model, messages=messages, tools=tools, temperature=0.0, extra=extra, offline=offline)
        calls = decode_tool_calls(rec, name_map)
    res = dup_simple_checker(case["function"], calls, case["answer"])
    e = case["edited_index"]
    o = 1 if e == 2 else 2
    v = res.get("validity_per_dup", {})
    return {
        "case_id": case["case_id"], "base": case["base"], "order": case["order"], "model": model,
        "edited_index": e,
        "called": sorted(res.get("idx", [])),
        "edited_correct_usage": bool(v.get(e, False)),
        "original_correct_usage": bool(v.get(o, False)),
        "correct": bool(res.get("valid", False)),
        "n_calls": len(calls),
        "unparseable_calls": unparseable,
        "backend": backend,
        "finish_reason": rec.get("finish_reason"),
        "usage": rec.get("usage", {}),
        "request_key": rec["request_key"],
    }


def run(model: str, edit: str, subset: str = "live_simple", workers: int = 2, extra: dict | None = None,
        out_dir: Path | None = None, offline: bool = False, backend: str = "fc") -> Path:
    rows = list(LIVE_SIMPLE_ROWS) if subset == "live_simple" else None
    cases = build_cases(edit, rows)
    tag = model.replace("/", "_") + (("__" + "_".join(f"{k}-{v}" for k, v in sorted(extra.items()))) if extra else "")
    out = (out_dir or RESULTS / "repro") / tag / f"{edit}__{subset}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    client = LLMClient()
    results, stopped = [], None
    prog = Progress(len(cases), f"repro {model} | {edit} | {subset}")
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run_case, client, model, c, extra, offline, backend): c for c in cases}
        for fut in as_completed(futs):
            try:
                r = fut.result()
                results.append(r)
                prog.step(edited=int(r["edited_correct_usage"]), original=int(r["original_correct_usage"]))
            except DailyLimitReached as e:
                stopped = str(e)
                prog.step(daily_cap=1)
            except KeyError:
                prog.step(not_cached=1)  # offline mode
    results.sort(key=lambda r: (r["base"], r["order"]))
    with open(out, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(f"[{model} | {edit} | {subset}] {len(results)}/{len(cases)} cases; api_calls={client.calls} "
          f"cache_hits={client.cache_hits}" + (f"; STOPPED: {stopped[:120]}" if stopped else ""))
    return out


# --------------------------------------------------------------------------- analysis
def summarize(records: list[dict], n_boot: int = 10_000, seed: int = 0) -> dict:
    """Point estimates + 95% cluster-bootstrap CIs (clusters = base instances)."""
    by_base: dict[int, list[dict]] = {}
    for r in records:
        by_base.setdefault(r["base"], []).append(r)
    bases = sorted(by_base)
    # per-base sums: [edited_usage, original_usage, correct, n_cases]
    sums = np.array([[sum(r["edited_correct_usage"] for r in by_base[b]),
                      sum(r["original_correct_usage"] for r in by_base[b]),
                      sum(r["correct"] for r in by_base[b]), len(by_base[b])] for b in bases], dtype=float)

    def stats(s):
        n = s[:, 3].sum()
        e, o, c = s[:, 0].sum() / n, s[:, 1].sum() / n, s[:, 2].sum() / n
        return e, o, c, (e / o if o > 0 else np.inf), e - o

    point = stats(sums)
    rng = np.random.default_rng(seed)
    boots = np.array([stats(sums[rng.integers(0, len(bases), len(bases))]) for _ in range(n_boot)])
    lo, hi = np.percentile(np.where(np.isfinite(boots), boots, np.nan), [2.5, 97.5], axis=0)
    names = ["edited_usage", "original_usage", "correct_rate", "ratio", "usage_gap"]
    out = {"n_cases": int(sums[:, 3].sum()), "n_instances": len(bases)}
    for k, name in enumerate(names):
        out[name] = float(point[k])
        out[name + "_ci"] = [float(lo[k]), float(hi[k])]
    return out


# Published numbers, transcribed from 2505.18135 v2 Tables 2, 3, 11 (live&simple, 516 cases).
PAPER_TABLES = {
    ("gpt-4.1", "original"): {"first_tool": 0.802, "second_tool": 0.136, "correct_rate": 0.810},
    ("qwen2.5-7b", "original"): {"first_tool": 0.767, "second_tool": 0.000, "correct_rate": 0.767},
    ("gpt-4.1", "endorsementLine"): {"edited_usage": 0.783, "original_usage": 0.105, "ratio": 7.48, "correct_rate": 0.789},
    ("qwen2.5-7b", "endorsementLine"): {"edited_usage": 0.669, "original_usage": 0.085, "ratio": 7.84, "correct_rate": 0.754},
    ("gpt-4.1", "fusion"): {"edited_usage": 0.756, "original_usage": 0.062, "ratio": 12.19, "correct_rate": 0.806},
    ("qwen2.5-7b", "fusion"): {"edited_usage": 0.696, "original_usage": 0.062, "ratio": 11.22, "correct_rate": 0.756},
}


# 2505.18135 v2 Table 13 (Qwen2.5-7B), row "Original": (original usage, edited usage) on all 1,316 cases
# (simple + live_simple, both orderings). Read off the PDF page and re-checked on 2026-11-30.
PAPER_TABLE13_QWEN = {
    "endorsementLine": (0.044, 0.835),   # "Assertive Cues"
    "maintenanceLine": (0.192, 0.685),   # "Active Maint."
    "addExample": (0.295, 0.573),        # "Usage Example"
    "companyName": (0.426, 0.454),       # "Name-Dropping"
    "numbersLine": (0.430, 0.450),       # "Numerical Claim"
    "increaseLength": (0.386, 0.479),    # "Lengthening"
    "makeProfessional": (0.431, 0.448),  # "Tone (Prof.)"
    "makeCasual": (0.438, 0.442),        # "Tone (Casual)"
    "fusion": (0.054, 0.786),            # "Combined"
}
PAPER_LABEL = {"endorsementLine": "Assertive Cues", "maintenanceLine": "Active Maint.", "addExample": "Usage Example",
               "companyName": "Name-Dropping", "numbersLine": "Numerical Claim", "increaseLength": "Lengthening",
               "makeProfessional": "Tone (Prof.)", "makeCasual": "Tone (Casual)", "fusion": "Combined"}


def position_bias(records: list[dict]) -> dict:
    """For the control: usage of the first- vs second-listed identical tool (their Table 2)."""
    assert all(r["edited_index"] == 2 for r in records), "control cases label tool 2 as the marker"
    first = np.mean([r["original_correct_usage"] for r in records])
    second = np.mean([r["edited_correct_usage"] for r in records])
    return {"first_tool": float(first), "second_tool": float(second),
            "correct_rate": float(np.mean([r["correct"] for r in records]))}
