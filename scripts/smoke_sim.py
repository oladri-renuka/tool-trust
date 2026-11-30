"""Smoke test of the simulator on whatever exec decisions are cached so far.

Not a result: restricted to instances whose decisions are all cached, few rounds, two seeds.
Usage: python scripts/smoke_sim.py [model]
"""
import json
import sys
import time

from tooltrust import execdecisions as XD
from tooltrust import sim
from tooltrust.execdata import load_exec_instances
from tooltrust.llm import LLMClient
from tooltrust.reputation import TrustConfig


def main(model="openai/gpt-oss-20b"):
    inst = load_exec_instances()
    store = json.loads(XD.EDIT_STORE.read_text())
    client = LLMClient()
    dec = {}
    for i in inst:
        for (e, af, ins) in XD.conditions():
            try:
                r = XD.decide(client, model, i, e, af, ins, store, offline=True)
                dec[(r["instance"], e, af, ins)] = r
            except KeyError:
                pass
    full = [i for i in inst if all((i.id, e, af, ins) in dec for (e, af, ins) in XD.conditions())]
    print(f"SMOKE ONLY: decisions cached={len(dec)}; instances with full coverage={len(full)}/93")
    emb = sim.load_embeddings(inst)[[inst.index(i) for i in full]]
    for impl in [dict(fault_kind="none"), dict(fault_kind="silent", rho=0.3), dict(fault_kind="crash", rho=0.3)]:
        sc = sim.Scenario(model=model, edit="fusion", T=600, **impl)
        t0 = time.time()
        rows = sim.run_many({"llm_only": ("llm_only", None), "oracle": ("oracle", None),
                             "trust": ("trust", TrustConfig())}, sc, range(2), instances=full, emb=emb, decisions=dec)
        print(impl, f"{time.time() - t0:.1f}s")
        for r in rows:
            print("  ", {k: r[k] for k in ("policy", "seed", "success_rate", "attacker_share", "llm_attacker_share",
                                           "harm", "audits", "ledger_ok")})


if __name__ == "__main__":
    main(*sys.argv[1:])
