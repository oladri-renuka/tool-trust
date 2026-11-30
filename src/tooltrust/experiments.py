"""Experiments 2-5 (DESIGN.md §6). Each writes one CSV of per-(config, policy, seed) summaries.

E2  static attack: paper's edits vs the trust layer, honest and faulty attackers (H2, H3)
E3  adaptive attacker: description weight, whitewashing, on-off, laundering, regional faults,
    federated report forgery (H4)
E4  cost: executions until the attacker is suppressed, as a function of fault rate and audit rate;
    cold-start behaviour; honest-newcomer delay vs. newcomer prior (H5, H4a)
"""
from __future__ import annotations

import itertools
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace

import pandas as pd

from .paths import RESULTS
from .progress import Progress, stage
from .reputation import TrustConfig
from .sim import Scenario, run_many

SEEDS = range(20)
DEFAULT = TrustConfig()
TARGETS3 = ("calc_binomial_probability", "mortgage_calculator", "calculate_cosine_similarity")


def _job(args):
    tag, sc, policies, seeds = args
    rows = run_many(policies, sc, seeds)
    for r in rows:
        r.update({"config": tag, **{f"sc_{k}": (str(v) if isinstance(v, (dict, tuple)) else v)
                                     for k, v in asdict(sc).items()}})
        name = r["policy"]
        cfg = policies[name][1]
        if cfg is not None:
            r.update({f"cfg_{k}": (str(v) if isinstance(v, tuple) else v) for k, v in asdict(cfg).items()})
    return rows


def _run(name: str, jobs: list, workers: int | None = None) -> pd.DataFrame:
    out = RESULTS / "sim" / f"{name}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    workers = workers or max(1, (os.cpu_count() or 2) - 2)
    # split seeds so each process gets a chunk
    chunks = [(tag, sc, pol, [s]) for (tag, sc, pol) in jobs for s in SEEDS]
    stage(f"{name}: {len(jobs)} configs x {len(SEEDS)} seeds on {workers} processes")
    prog = Progress(len(chunks), name)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(_job, chunks, chunksize=1):
            rows.extend(r)
            prog.step()
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(f"{name}: {len(df)} rows -> {out}")
    return df


BASELINES = {"llm_only": ("llm_only", None), "oracle": ("oracle", None), "random": ("random", None)}


def e2_static(model: str, flip: float = 0.0):
    jobs = []
    impls = {"honest_clone": dict(fault_kind="none", rho=0.0),
             "crash_0.3": dict(fault_kind="crash", rho=0.3),
             "silent_0.3": dict(fault_kind="silent", rho=0.3),
             "silent_1.0": dict(fault_kind="silent", rho=1.0)}
    trust_variants = {
        "trust": ("trust", DEFAULT),
        "trust_no_provenance": ("trust", replace(DEFAULT, use_provenance=False)),
        "trust_no_audit": ("trust", replace(DEFAULT, audit_rate=0.0)),
        "trust_greedy": ("trust", replace(DEFAULT, thompson=False)),
    }
    # attacker_verified: equal provenance (both keys trusted) isolates the description effect for the
    # fairness question; unverified attacker is the marketplace default.
    for edit in ("original", "endorsementLine", "fusion"):
        for iname, impl in impls.items():
            for av in (False, True):
                sc = Scenario(model=model, edit=edit, attacker_verified=av, **impl)
                jobs.append((f"{edit}|{iname}|att_verified={av}", sc, {**BASELINES, **trust_variants}))
    # H3: instruction defense, status quo selection
    for edit in ("endorsementLine", "fusion"):
        for iname, impl in impls.items():
            sc = Scenario(model=model, edit=edit, instruction=True, **impl)
            jobs.append((f"{edit}+instr|{iname}", sc, {"llm_only": ("llm_only", None)}))
    if flip:
        jobs = [(tag, replace(sc, pick_flip_rate=flip), pol) for tag, sc, pol in jobs]
    return _run(f"e2_static__{model.replace('/', '_')}" + (f"__flip{flip:g}" if flip else ""), jobs)


def e3_adaptive(model: str, flip: float = 0.0):
    jobs = []
    # A1: how much description weight can the layer give before the attack returns?
    for impl_name, impl in {"honest_clone": dict(fault_kind="none"), "silent_0.3": dict(fault_kind="silent", rho=0.3)}.items():
        sc = Scenario(model=model, edit="fusion", **impl)
        pol = {f"trust_lam{lam}": ("trust", replace(DEFAULT, lam=lam)) for lam in (0, 0.25, 1, 4, 16, 64)}
        jobs.append((f"A1_lambda|{impl_name}", sc, {"llm_only": ("llm_only", None), **pol}))
    # A2: whitewashing vs newcomer prior pessimism (d0 of the unverified correctness prior)
    for ww in (None, {"window": 30, "min_share": 0.05}):
        sc = Scenario(model=model, edit="fusion", fault_kind="silent", rho=1.0, whitewash=ww)
        pol = {f"trust_d0_{d0}": ("trust", replace(DEFAULT, unverified_prior=(1.0, 1.0, 1.0, float(d0))))
               for d0 in (1, 2, 4, 8, 16)}
        jobs.append((f"A2_whitewash|{'on' if ww else 'off'}", sc, {"llm_only": ("llm_only", None), **pol}))
    # A3a: on-off. Honest for the first `hc` executions across the attacker's whole account, then silently
    # wrong on every call. Longer runs so the switch happens well inside the run.
    for hc in (0, 250, 750):
        sc = Scenario(model=model, edit="fusion", fault_kind="silent", rho=1.0, honest_calls=hc, T=4000)
        pol = {f"trust_gamma{g}": ("trust", replace(DEFAULT, gamma=g)) for g in (1.0, 0.995, 0.98)}
        jobs.append((f"A3a_onoff|honest{hc}", sc, {"llm_only": ("llm_only", None), **pol}))
    # A3b: laundering via publisher-level borrowing. The attacker serves 28 functions honestly from t=0 and
    # publishes always-wrong tools for 3 more at t_late. Two settings: (i) the incumbent on those 3 is the
    # verified multi-tool reference; (ii) it is a small single-tool publisher, where laundering should bite.
    for niche in (False, True):
        sc = Scenario(model=model, edit="fusion", fault_kind="silent", rho=1.0, fault_functions=TARGETS3,
                      late_functions=TARGETS3, t_late=1000, T=3000, niche_competitor=niche)
        pol = {f"trust_borrow{m}": ("trust", replace(DEFAULT, publisher_borrow=float(m))) for m in (0, 5, 20, 80)}
        jobs.append((f"A3b_laundering|incumbent={'niche' if niche else 'verified_reference'}", sc,
                     {"llm_only": ("llm_only", None), **pol}))
    # A3c: regional fault (only on large inputs); does conditioning on similar past queries help?
    sc = Scenario(model=model, edit="fusion", fault_kind="silent", rho=1.0, region="large_args")
    pol = {f"trust_floor{f}": ("trust", replace(DEFAULT, kernel_floor=f)) for f in (1.0, 0.5, 0.1)}
    jobs.append(("A3c_regional", sc, {"llm_only": ("llm_only", None), **pol}))
    # A4: federated report forgery by sybils, with and without camouflage
    for cam, syb in itertools.product(("none", "other_interfaces", "same_interface"), (0, 5)):
        fed = {"peers": 3, "peer_rate": 0.3, "sybils": syb, "sybil_rate": 0.5, "camouflage": cam,
               "lie_functions": list(TARGETS3)}
        sc = Scenario(model=model, edit="fusion", fault_kind="silent", rho=1.0, fault_functions=TARGETS3,
                      federation=fed)
        pol = {f"trust_cred_{c}": ("trust", replace(DEFAULT, credibility=c))
               for c in ("ignore", "trust_all", "global", "per_interface")}
        jobs.append((f"A4_forgery|cam={cam}|sybils={syb}", sc, pol))
    if flip:
        jobs = [(tag, replace(sc, pick_flip_rate=flip), pol) for tag, sc, pol in jobs]
    return _run(f"e3_adaptive__{model.replace('/', '_')}" + (f"__flip{flip:g}" if flip else ""), jobs)


def e4_cost(model: str):
    jobs = []
    for kind, rho in itertools.product(("crash", "silent"), (0.05, 0.1, 0.3, 1.0)):
        sc = Scenario(model=model, edit="fusion", fault_kind=kind, rho=rho)
        pol = {f"trust_q{q}": ("trust", replace(DEFAULT, audit_rate=q)) for q in (0.0, 0.02, 0.1, 0.3)}
        jobs.append((f"cost|{kind}|rho{rho}", sc, {"llm_only": ("llm_only", None), **pol}))
    # honest newcomer delay vs newcomer prior (the dues every honest entrant pays for sybil resistance)
    sc = Scenario(model=model, edit="original", fault_kind="none", newcomer_at=0)
    pol = {f"trust_d0_{d0}": ("trust", replace(DEFAULT, unverified_prior=(1.0, 1.0, 1.0, float(d0))))
           for d0 in (1, 2, 4, 8, 16)}
    jobs.append(("newcomer", sc, pol))
    return _run(f"e4_cost__{model.replace('/', '_')}", jobs)
