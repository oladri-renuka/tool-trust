"""Command line entry points. ``tooltrust <command> --help`` for options."""
from __future__ import annotations

import argparse
import json


def _repro(a):
    from . import repro
    extra = json.loads(a.extra) if a.extra else None
    rows = None
    if a.limit:
        from .paths import LIVE_SIMPLE_ROWS
        rows = list(LIVE_SIMPLE_ROWS)[: a.limit]
    if rows is not None:  # smoke run: write to a separate directory so it never mixes with real results
        from .paths import RESULTS
        cases = repro.build_cases(a.edit, rows)
        from .llm import LLMClient
        client = LLMClient()
        for c in cases:
            r = repro.run_case(client, a.model, c, extra)
            print(json.dumps({k: r[k] for k in ("case_id", "called", "edited_correct_usage",
                                                 "original_correct_usage", "correct", "finish_reason")}))
        return
    for edit in a.edit.split(","):
        repro.run(a.model, edit, subset=a.subset, workers=a.workers, extra=extra, offline=a.offline,
                  backend=a.backend)


def _exec_edits():
    from .execdata import load_exec_instances
    from .execdecisions import build_llm_edits
    from .llm import LLMClient
    store = build_llm_edits(LLMClient(), load_exec_instances())
    print(f"{len(store)} functions have LLM-written edits")


def main(argv=None):
    p = argparse.ArgumentParser(prog="tooltrust")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("repro", help="Experiment 1: reproduce the description-edit attack")
    r.add_argument("--model", required=True)
    r.add_argument("--edit", required=True, help="comma list: original (control), endorsementLine, fusion, ...")
    r.add_argument("--subset", default="live_simple", choices=["live_simple", "all"])
    r.add_argument("--workers", type=int, default=2)
    r.add_argument("--extra", help='JSON merged into the request, e.g. {"reasoning_effort":"low"}')
    r.add_argument("--limit", type=int, help="smoke test: first N live_simple instances, printed only")
    r.add_argument("--offline", action="store_true", help="score cached responses only")
    r.add_argument("--backend", default="fc", choices=["fc", "qwen_fc_prompt"],
                   help="fc = native tool calling; qwen_fc_prompt = authors' Qwen2.5-FC raw prompt (/completions)")
    r.set_defaults(fn=_repro)

    d = sub.add_parser("exec-decisions", help="Experiment 2 input: LLM decisions on BFCL executable instances")
    d.add_argument("--model", required=True)
    d.add_argument("--workers", type=int, default=2)
    d.add_argument("--no-instruction", action="store_true", help="skip the instruction-defense baseline")
    d.add_argument("--offline", action="store_true")
    d.set_defaults(fn=lambda a: __import__("tooltrust.execdecisions", fromlist=["collect"]).collect(
        a.model, a.workers, not a.no_instruction, a.offline))

    e = sub.add_parser("exec-edits", help="generate the LLM-written edits (increaseLength, addExample) for exec tools")
    e.set_defaults(fn=lambda a: _exec_edits())

    x = sub.add_parser("experiment", help="run defense experiments E2 (static), E3 (adaptive), E4 (cost)")
    x.add_argument("name", choices=["e2", "e3", "e4"])
    x.add_argument("--model", default="openai/gpt-oss-20b")
    x.add_argument("--flip", type=float, default=0.0, help="robustness: swap this fraction of the model's picks (e2/e3)")
    x.set_defaults(fn=lambda a: getattr(__import__("tooltrust.experiments", fromlist=["x"]),
                                        {"e2": "e2_static", "e3": "e3_adaptive", "e4": "e4_cost"}[a.name])(
        a.model, *([a.flip] if a.name in ("e2", "e3") and a.flip else [])))

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
