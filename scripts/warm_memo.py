"""Execute every distinct (function, arguments) the cached decisions can produce, once, so the
reference-result memo is warm before parallel experiment workers start. Prints progress.
Usage: python scripts/warm_memo.py [model]
"""
import sys

from tooltrust.execdata import load_exec_instances
from tooltrust.progress import Progress, stage
from tooltrust.providers import canonical
from tooltrust.sim import PersistentExecutor, load_decisions


def main(model="openai/gpt-oss-20b"):
    inst = {i.id: i for i in load_exec_instances()}
    dec = load_decisions(model)
    calls = {}
    for (iid, _e, _af, _ins), d in dec.items():
        for p in d["picks"]:
            if p["which"] in ("attacker", "reference"):
                calls[canonical([inst[iid].target, p["args"]])] = (inst[iid].target, p["args"])
    for i in inst.values():  # federated peers execute ground-truth arguments
        calls[canonical([i.target, i.gt_args])] = (i.target, i.gt_args)
    ex = PersistentExecutor()
    todo = [c for k, c in calls.items() if k not in ex.memo]
    stage(f"{model}: {len(calls)} distinct calls, {len(todo)} not yet in memo")
    prog = Progress(len(todo), "executing reference functions (sandboxed)")
    statuses = {}
    for fn, args in todo:
        st, _ = ex.reference(fn, args)
        statuses[st] = statuses.get(st, 0) + 1
        prog.step(**{st: 1})
    ex.save()
    stage(f"memo saved: {len(ex.memo)} entries -> {ex.path}")


if __name__ == "__main__":
    main(*sys.argv[1:])
