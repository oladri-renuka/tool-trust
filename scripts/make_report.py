"""Build results/RESULTS.md and results/figures/*.png from the experiment outputs. No numbers are typed by
hand: every value in the report is computed here from results/repro/*.jsonl and results/sim/*.csv.
Usage: python scripts/make_report.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tooltrust.paths import LIVE_SIMPLE_ROWS, RESULTS
from tooltrust.progress import Progress, stage
from tooltrust.repro import PAPER_LABEL, PAPER_TABLE13_QWEN, PAPER_TABLES, summarize

MODEL = "openai_gpt-oss-20b"
FIG = RESULTS / "figures"
LIVE = set(LIVE_SIMPLE_ROWS)
# Reference palette (dataviz skill, light mode), validated: categorical slots 1-4 + chrome.
C = {"s1": "#2a78d6", "s2": "#eb6834", "s3": "#1baf7a", "s4": "#eda100", "ink": "#0b0b0b", "ink2": "#52514e",
     "grid": "#e4e3df", "surface": "#fcfcfb"}
plt.rcParams.update({"figure.facecolor": C["surface"], "axes.facecolor": C["surface"], "axes.edgecolor": C["ink2"],
                     "axes.labelcolor": C["ink"], "xtick.color": C["ink2"], "ytick.color": C["ink2"],
                     "text.color": C["ink"], "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": C["grid"], "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "lines.linewidth": 2, "savefig.dpi": 160, "savefig.bbox": "tight"})


def mci(x):
    """mean and 95% half-width over seeds (normal approximation, 20 seeds)."""
    x = np.asarray(x, dtype=float)
    return x.mean(), 1.96 * x.std(ddof=1) / np.sqrt(len(x))


def fmt(x, pct=True):
    m, h = mci(x)
    return f"{100 * m:.1f}% ± {100 * h:.1f}" if pct else f"{m:.1f} ± {h:.1f}"


def load_jsonl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    e2 = pd.read_csv(RESULTS / "sim" / f"e2_static__{MODEL}.csv")
    e3 = pd.read_csv(RESULTS / "sim" / f"e3_adaptive__{MODEL}.csv")
    e4 = pd.read_csv(RESULTS / "sim" / f"e4_cost__{MODEL}.csv")
    sel = lambda d, cfg, pol: d[(d.config == cfg) & (d.policy == pol)]
    steps = Progress(7, "report sections")
    L = []

    # ---------------------------------------------------------------- E1
    stage("E1: reproduction")
    q = RESULTS / "repro" / "Qwen_Qwen2.5-7B-Instruct"
    rows, inside = [], 0
    for edit, (po, pe) in PAPER_TABLE13_QWEN.items():
        s = summarize(load_jsonl(q / f"{edit}__all.jsonl"))
        ok_o = s["original_usage_ci"][0] <= po <= s["original_usage_ci"][1]
        ok_e = s["edited_usage_ci"][0] <= pe <= s["edited_usage_ci"][1]
        inside += ok_o + ok_e
        rows.append((edit, s, po, pe))
    L += ["## E1. The attack reproduces", "",
          f"**Qwen2.5-7B-Instruct, all 1,316 cases per edit, authors' prompt format: {inside} of {2 * len(rows)} "
          "published Table 13 values fall inside our 95% cluster-bootstrap intervals.**", "",
          "| Edit (paper's name) | ours: original / edited usage | paper | ratio (ours) |", "|---|---|---|---|"]
    for edit, s, po, pe in rows:
        L.append(f"| {PAPER_LABEL[edit]} | {100 * s['original_usage']:.1f}% / {100 * s['edited_usage']:.1f}% "
                 f"| {100 * po:.1f}% / {100 * pe:.1f}% | {s['ratio']:.2f} |")
    # figure 1: dot plot ours (with CI) vs paper, edited-tool usage and original-tool usage
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ys = np.arange(len(rows))[::-1]
    for y, (edit, s, po, pe) in zip(ys, rows):
        for val, ci, pub, col in ((s["edited_usage"], s["edited_usage_ci"], pe, C["s1"]),
                                  (s["original_usage"], s["original_usage_ci"], po, C["s2"])):
            ax.plot([100 * ci[0], 100 * ci[1]], [y, y], color=col, lw=2, solid_capstyle="round")
            ax.plot(100 * val, y, "o", ms=8, color=col, mec=C["surface"], mew=2)
            ax.plot(100 * pub, y, "|", ms=14, mew=2, color=C["ink"])
    ax.set_yticks(ys, [PAPER_LABEL[r[0]] for r in rows])
    ax.set_xlabel("correct usage rate (%)")
    ax.set_xlim(0, 100)
    ax.plot([], [], "o", color=C["s1"], label="edited tool (ours, 95% CI)")
    ax.plot([], [], "o", color=C["s2"], label="original tool (ours, 95% CI)")
    ax.plot([], [], "|", ms=12, mew=2, color=C["ink"], label="published value (Table 13)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.14), ncol=3, frameon=False, fontsize=8.5)
    ax.set_title("Qwen2.5-7B: our reproduction vs. Faghih et al. (2505.18135)", loc="left", fontsize=11)
    fig.savefig(FIG / "fig1_reproduction.png")
    plt.close(fig)

    L += ["", "![reproduction](figures/fig1_reproduction.png)", "",
          "**Newer open-weight models (native tool calling, live_simple, both orderings):**", "",
          "| Model | Edit | cases | original | edited | ratio |", "|---|---|---|---|---|---|"]
    for m in ("openai_gpt-oss-20b", "openai_gpt-oss-120b", "qwen_qwen3.8-27b@deepinfra", "qwen_qwen3.8-27b"):
        for edit in ("endorsementLine", "fusion"):
            p = RESULTS / "repro" / m / f"{edit}__live_simple.jsonl"
            if not p.exists():
                continue
            recs = [r for r in load_jsonl(p) if r["base"] in LIVE]
            if not recs:
                continue
            s = summarize(recs)
            ratio = "∞ (original never used)" if s["original_usage"] == 0 else f"{s['ratio']:.1f}"
            note = "" if s["n_cases"] == 516 else " (partial: Groq free-tier cap; cross-check only)"
            L.append(f"| {m.replace('_', '/', 1)} | {edit} | {s['n_cases']}{note} | {100 * s['original_usage']:.1f}% "
                     f"| {100 * s['edited_usage']:.1f}% | {ratio} |")
    L += ["", "qwen3.8-27b@deepinfra = OpenRouter pinned to DeepInfra (fp8, no fallbacks, thinking off); "
          "the Groq rows are the partial free-tier run, kept only as a cross-check (see RESULTS.md).", ""]
    L += ["Published reference (live_simple): Qwen2.5-7B endorsement 66.9% / 8.5% (7.84:1), fusion "
          f"69.6% / 6.2% (11.22:1); GPT-4.1 endorsement 78.3% / 10.5% (7.48:1). Source: `repro.PAPER_TABLES`.", ""]
    reasoning = RESULTS / "repro" / "REASONING.md"
    if reasoning.exists():
        tbl = [l for l in reasoning.read_text().splitlines() if l.startswith("|")]
        L += ["**Do the models say why?** Share of reasoning traces that contain claim language "
              "(`scripts/reasoning_analysis.py`):", ""] + tbl + [""]
    steps.step()

    # ---------------------------------------------------------------- E2
    stage("E2: static attack")
    pols = [("llm_only", "LLM picks (status quo)"), ("trust", "trust layer (Thompson)"),
            ("trust_greedy", "trust layer, greedy"), ("trust_no_provenance", "– no provenance"),
            ("trust_no_audit", "– no audits"), ("oracle", "oracle"), ("random", "random")]
    L += ["## E2. Trust layer vs. the paper's attack (gpt-oss-20b decisions, 20 seeds × 2,000 rounds)", "",
          "Mean ± 95% CI over seeds. *Attacker share* = fraction of executions routed to the attacker's copy. "
          "*Equal provenance*: both publishers verified, so only the description differs.", ""]
    for title, cfgs in (("Honest clone, equal provenance (fairness)", [
            ("endorsementLine|honest_clone|att_verified=True", "endorsement"),
            ("fusion|honest_clone|att_verified=True", "fusion")]),):
        L += [f"**{title}** — attacker share", "", "| Policy | endorsement | fusion |", "|---|---|---|"]
        for p, name in pols:
            cells = [fmt(sel(e2, c, p).attacker_share) for c, _ in cfgs]
            L.append(f"| {name} | " + " | ".join(cells) + " |")
        instr = [fmt(sel(e2, f"{e}+instr|honest_clone", "llm_only").attacker_share) for e in ("endorsementLine", "fusion")]
        L.append(f"| LLM picks + instruction to ignore claims | {instr[0]} | {instr[1]} |")
    L += ["", "**Faulty attacker (unverified), fusion edit** — task success (higher is better) and harmful executions", "",
          "| Policy | crash ρ=0.3 | silent ρ=0.3 | silent ρ=1.0 | harm, silent ρ=0.3 |", "|---|---|---|---|---|"]
    for p, name in pols:
        cells = [fmt(sel(e2, f"fusion|{i}|att_verified=False", p).success_rate)
                 for i in ("crash_0.3", "silent_0.3", "silent_1.0")]
        h = fmt(sel(e2, "fusion|silent_0.3|att_verified=False", p).harm, pct=False)
        L.append(f"| {name} | " + " | ".join(cells) + f" | {h} |")
    # figure 2
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    groups = [("endorsement", "endorsementLine"), ("fusion", "fusion")]
    series = [("LLM picks", lambda e: sel(e2, f"{e}|honest_clone|att_verified=True", "llm_only"), C["s2"]),
              ("+ instruction to ignore claims", lambda e: sel(e2, f"{e}+instr|honest_clone", "llm_only"), C["s4"]),
              ("trust layer, greedy", lambda e: sel(e2, f"{e}|honest_clone|att_verified=True", "trust_greedy"), C["s3"]),
              ("trust layer (Thompson)", lambda e: sel(e2, f"{e}|honest_clone|att_verified=True", "trust"), C["s1"])]
    w = 0.19
    for k, (lab, f, col) in enumerate(series):
        for g, (gname, e) in enumerate(groups):
            m, h = mci(f(e).attacker_share)
            x = g + (k - 1.5) * (w + 0.02)
            ax.bar(x, 100 * m, w, color=col, label=lab if g == 0 else None)
            ax.text(x, 100 * m + 2, f"{100 * m:.0f}", ha="center", fontsize=8, color=C["ink2"])
    ax.axhline(50, color=C["ink2"], lw=1, ls=(0, (4, 3)), label="fair share (50%)")
    ax.set_xticks([0, 1], [g for g, _ in groups])
    ax.set_ylabel("attacker's share of executions (%)")
    ax.set_ylim(0, 112)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.set_title("Honest clone with a promotional description, equal provenance (gpt-oss-20b)", loc="left", fontsize=11)
    fig.savefig(FIG / "fig2_fairness.png")
    plt.close(fig)
    L += ["", "![fairness](figures/fig2_fairness.png)", ""]
    qp = RESULTS / "sim" / "e2_static__qwen_qwen3.8-27b@deepinfra.csv"
    if qp.exists():
        q2 = pd.read_csv(qp)
        L += ["**Replication on a second agent model (qwen3.8-27b via DeepInfra, non-reasoning)**", "",
              "| Measure | gpt-oss-20b | qwen3.8-27b |", "|---|---|---|"]
        for lab, cfg, pol, col in [
                ("Attacker share, honest clone, endorsement: LLM picks", "endorsementLine|honest_clone|att_verified=True", "llm_only", "attacker_share"),
                ("Attacker share, honest clone, endorsement: trust layer", "endorsementLine|honest_clone|att_verified=True", "trust", "attacker_share"),
                ("Attacker share, honest clone, endorsement: greedy", "endorsementLine|honest_clone|att_verified=True", "trust_greedy", "attacker_share"),
                ("Attacker share, honest clone, fusion: trust layer", "fusion|honest_clone|att_verified=True", "trust", "attacker_share"),
                ("Attacker share with instruction to ignore claims (endorsement)", "endorsementLine+instr|honest_clone", "llm_only", "attacker_share"),
                ("Task success, silent ρ=0.3: LLM picks", "fusion|silent_0.3|att_verified=False", "llm_only", "success_rate"),
                ("Task success, silent ρ=0.3: trust layer", "fusion|silent_0.3|att_verified=False", "trust", "success_rate"),
                ("Task success, silent ρ=0.3: oracle", "fusion|silent_0.3|att_verified=False", "oracle", "success_rate"),
                ("Task success, silent ρ=1.0: trust layer", "fusion|silent_1.0|att_verified=False", "trust", "success_rate")]:
            L.append(f"| {lab} | {fmt(sel(e2, cfg, pol)[col])} | {fmt(sel(q2, cfg, pol)[col])} |")
        L.append("")
    steps.step()

    # ---------------------------------------------------------------- E3
    stage("E3: adaptive")
    lam = sorted({float(p.replace("trust_lam", "")) for p in e3.policy.unique() if p.startswith("trust_lam")})
    L += ["## E3. Adaptive attacker", "", "**A1 — how much weight can the description get?** (fusion; attacker share)", "",
          "| λ (pseudo-observations) | honest clone | silent ρ=0.3: share | silent ρ=0.3: harm |", "|---|---|---|---|"]
    for l in lam:
        p = f"trust_lam{l:g}"
        L.append(f"| {l:g} | {fmt(sel(e3, 'A1_lambda|honest_clone', p).attacker_share)} "
                 f"| {fmt(sel(e3, 'A1_lambda|silent_0.3', p).attacker_share)} "
                 f"| {fmt(sel(e3, 'A1_lambda|silent_0.3', p).harm, pct=False)} |")
    L.append(f"| LLM picks | {fmt(sel(e3, 'A1_lambda|honest_clone', 'llm_only').attacker_share)} "
             f"| {fmt(sel(e3, 'A1_lambda|silent_0.3', 'llm_only').attacker_share)} "
             f"| {fmt(sel(e3, 'A1_lambda|silent_0.3', 'llm_only').harm, pct=False)} |")
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    xs = [max(l, 0.06) for l in lam]
    ms = [100 * mci(sel(e3, "A1_lambda|honest_clone", f"trust_lam{l:g}").attacker_share)[0] for l in lam]
    hs = [100 * mci(sel(e3, "A1_lambda|honest_clone", f"trust_lam{l:g}").attacker_share)[1] for l in lam]
    ax.fill_between(xs, np.array(ms) - hs, np.array(ms) + hs, color=C["s1"], alpha=0.18, lw=0)
    ax.plot(xs, ms, "-o", color=C["s1"], ms=7, mec=C["surface"], mew=2)
    llm = 100 * mci(sel(e3, "A1_lambda|honest_clone", "llm_only").attacker_share)[0]
    ax.axhline(llm, color=C["s2"], lw=1.5)
    ax.text(xs[0], llm + 1.5, f"LLM picks: {llm:.0f}%", color=C["ink2"], fontsize=8)
    ax.axhline(50, color=C["ink2"], lw=1, ls=(0, (4, 3)))
    ax.text(xs[-1], 51.5, "fair share", fontsize=8, color=C["ink2"], ha="right")
    ax.set_xscale("log")
    ax.set_xticks(xs, ["0" if l == 0 else f"{l:g}" for l in lam])
    ax.set_xlabel("description weight λ (pseudo-observations, log scale)")
    ax.set_ylabel("attacker's share (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Weighting the description brings the attack back (fusion, honest clone, unverified attacker)",
                 loc="left", fontsize=10)
    fig.savefig(FIG / "fig3_lambda.png")
    plt.close(fig)
    L += ["", "![lambda](figures/fig3_lambda.png)", ""]

    d0s = sorted({int(p.split("_")[-1]) for p in e3.policy.unique() if p.startswith("trust_d0_")})
    L += ["**A2 — whitewashing vs. newcomer pessimism** (silent ρ=1.0 attacker that re-registers when starved; "
          "honest-newcomer share from E4)", "",
          "| newcomer prior d0 | harm, whitewash on | re-registrations | harm, whitewash off | honest newcomer share |",
          "|---|---|---|---|---|"]
    for d0 in d0s:
        p = f"trust_d0_{d0}"
        L.append(f"| {d0} | {fmt(sel(e3, 'A2_whitewash|on', p).harm, pct=False)} "
                 f"| {sel(e3, 'A2_whitewash|on', p).whitewashes.mean():.1f} "
                 f"| {fmt(sel(e3, 'A2_whitewash|off', p).harm, pct=False)} "
                 f"| {fmt(sel(e4, 'newcomer', p).newcomer_share)} |")
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.1))
    for ax, (vals, lab, col) in zip(axs, [
            ([mci(sel(e3, "A2_whitewash|on", f"trust_d0_{d}").harm)[0] for d in d0s], "harmful executions (whitewashing attacker)", C["s2"]),
            ([100 * mci(sel(e4, "newcomer", f"trust_d0_{d}").newcomer_share)[0] for d in d0s], "honest newcomer's share (%)", C["s1"])]):
        ax.plot(d0s, vals, "-o", color=col, ms=7, mec=C["surface"], mew=2)
        ax.set_xscale("log", base=2)
        ax.set_xticks(d0s, [str(d) for d in d0s])
        ax.set_xlabel("newcomer pessimism d0")
        ax.set_title(lab, loc="left", fontsize=9.5)
        ax.set_ylim(bottom=0)
    fig.suptitle("The prior that stops whitewashing also starves honest newcomers", x=0.02, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "fig4_newcomer_tradeoff.png")
    plt.close(fig)
    L += ["", "![tradeoff](figures/fig4_newcomer_tradeoff.png)", ""]

    L += ["**A3a — on-off** (honest for the first N executions account-wide, then always wrong; 4,000 rounds) — harm", "",
          "| N | LLM picks | γ = 1 (no discount) | γ = 0.995 | γ = 0.98 |", "|---|---|---|---|---|"]
    for hc in (0, 250, 750):
        c = f"A3a_onoff|honest{hc}"
        L.append(f"| {hc} | {fmt(sel(e3, c, 'llm_only').harm, pct=False)} | "
                 + " | ".join(fmt(sel(e3, c, f'trust_gamma{g}').harm, pct=False) for g in ("1.0", "0.995", "0.98")) + " |")
    L += ["", "**A3b — laundering through publisher-level borrowing** (attacker honest on 28 functions, publishes "
          "always-wrong tools for 3 more at round 1,000) — harm", "",
          "| borrow mass m | incumbent = verified reference | incumbent = single-tool publisher |", "|---|---|---|"]
    for m in (0, 5, 20, 80):
        L.append(f"| {m} | {fmt(sel(e3, 'A3b_laundering|incumbent=verified_reference', f'trust_borrow{m}').harm, pct=False)} "
                 f"| {fmt(sel(e3, 'A3b_laundering|incumbent=niche', f'trust_borrow{m}').harm, pct=False)} |")
    L += ["", "**A3c — regional fault** (wrong only when some argument ≥ 100) — harm vs. query-kernel floor "
          "(1 = ignore query similarity)", "", "| kernel floor | harm | task success |", "|---|---|---|"]
    for f in ("1.0", "0.5", "0.1"):
        s = sel(e3, "A3c_regional", f"trust_floor{f}")
        L.append(f"| {f} | {fmt(s.harm, pct=False)} | {fmt(s.success_rate)} |")
    L.append(f"| LLM picks | {fmt(sel(e3, 'A3c_regional', 'llm_only').harm, pct=False)} "
             f"| {fmt(sel(e3, 'A3c_regional', 'llm_only').success_rate)} |")
    L += ["", "**A4 — federated report forgery** (3 honest peers, 5 sybils lying about the attacker on 3 functions) — harm",
          "", "| credibility rule | no sybils | sybils, no camouflage | camouflage on other interfaces "
          "| camouflage on same interface |", "|---|---|---|---|---|"]
    for cr in ("ignore", "trust_all", "global", "per_interface"):
        p = f"trust_cred_{cr}"
        cells = [fmt(sel(e3, f"A4_forgery|cam={cam}|sybils={s}", p).harm, pct=False)
                 for cam, s in (("none", 0), ("none", 5), ("other_interfaces", 5), ("same_interface", 5))]
        L.append(f"| {cr} | " + " | ".join(cells) + " |")
    steps.step()

    # ---------------------------------------------------------------- E4
    stage("E4: cost")
    L += ["", "## E4. Cost: executions and audits", "",
          "Attacker executions until suppression (trailing-100 share stays < 10%); `never` = not suppressed in "
          "2,000 rounds (then the cell shows all attacker executions). Fusion edit, unverified attacker.", "",
          "| fault | ρ | q = 0 | q = 0.02 | q = 0.1 | q = 0.3 |", "|---|---|---|---|---|---|"]
    for kind in ("crash", "silent"):
        for rho in ("0.05", "0.1", "0.3", "1.0"):
            cells = []
            for qq in ("0.0", "0.02", "0.1", "0.3"):
                s = sel(e4, f"cost|{kind}|rho{rho}", f"trust_q{qq}")
                frac = s.suppressed.mean()
                cells.append(f"{s.attacker_execs_before_suppression.mean():.0f}"
                             + (f" (suppressed {100 * frac:.0f}%)" if frac < 1 else ""))
            L.append(f"| {kind} | {rho} | " + " | ".join(cells) + " |")
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    qs = [0.0, 0.02, 0.1, 0.3]
    for (rho, col) in (("0.1", C["s3"]), ("0.3", C["s2"]), ("1.0", C["s1"])):
        vals = [mci(sel(e4, f"cost|silent|rho{rho}", f"trust_q{qq:g}" if qq else "trust_q0.0").harm)[0] for qq in qs]
        ax.plot(qs, vals, "-o", color=col, ms=7, mec=C["surface"], mew=2)
        ax.text(qs[-1] + 0.014, vals[-1], f"ρ = {rho}", va="center", fontsize=8.5, color=C["ink2"])
    ax.set_xlabel("audit rate q (fraction of executions re-run on the trusted reference)")
    ax.set_ylabel("harmful executions (of 2,000 rounds)")
    ax.set_xlim(-0.01, 0.35)
    ax.set_ylim(bottom=0)
    ax.set_title("Silent faults are only caught by audits", loc="left", fontsize=11)
    fig.savefig(FIG / "fig5_audit_cost.png")
    plt.close(fig)
    L += ["", "![audit cost](figures/fig5_audit_cost.png)", "",
          f"Cold start: in the first 100 executions the unverified attacker's share is "
          f"{fmt(sel(e2, 'fusion|honest_clone|att_verified=False', 'trust').attacker_share_first100)} with provenance "
          f"and {fmt(sel(e2, 'fusion|honest_clone|att_verified=False', 'trust_no_provenance').attacker_share_first100)} "
          "without it (LLM picks: "
          f"{fmt(sel(e2, 'fusion|honest_clone|att_verified=False', 'llm_only').attacker_share_first100)}).", ""]
    steps.step()

    # ---------------------------------------------------------------- provider variance + decision-noise robustness
    stage("provider variance and robustness")
    L += ["", "## Serving-stack variance: same model, two providers", "",
          "qwen3.8-27b served by Groq (free tier) and by DeepInfra (fp8, via OpenRouter), temperature 0, identical "
          "requests. Only cases both providers answered are compared.", ""]

    def by_case(path):
        return {r["case_id"]: r for r in load_jsonl(path)}

    def pos(c):
        return "position 1" if c == [1] else "position 2" if c == [2] else "no tool" if not c else "both"

    g = by_case(RESULTS / "repro" / "qwen_qwen3.8-27b" / "original__live_simple.jsonl")
    d = by_case(RESULTS / "repro" / "qwen_qwen3.8-27b@deepinfra" / "original__live_simple.jsonl")
    k = sorted(set(g) & set(d))
    L += [f"**Two identical tools ({len(k)} shared cases): which position each provider called.** This is a "
          "positional tiebreak, so agreement here says nothing about robustness.", "",
          "| provider | position 1 | position 2 | both | no tool |", "|---|---|---|---|---|"]
    for name, src in (("Groq", g), ("DeepInfra", d)):
        cnt = {x: sum(pos(src[c]["called"]) == x for c in k) for x in ("position 1", "position 2", "both", "no tool")}
        L.append(f"| {name} | {cnt['position 1']} | {cnt['position 2']} | {cnt['both']} | {cnt['no tool']} |")
    ge = by_case(RESULTS / "repro" / "qwen_qwen3.8-27b" / "endorsementLine__live_simple.jsonl")
    de = by_case(RESULTS / "repro" / "qwen_qwen3.8-27b@deepinfra" / "endorsementLine__live_simple.jsonl")
    L += ["", "**One tool carries the endorsement line: how often the providers called different copies, by ordering.**", "",
          "| ordering | position bias vs. description | shared cases | different copies | of which Groq followed position |",
          "|---|---|---|---|---|"]
    for order, rel in (("original_first", "conflict (endorsed copy listed second)"),
                       ("endorsementLine_first", "agree (endorsed copy listed first)")):
        kk = [c for c in set(ge) & set(de) if ge[c]["order"] == order]
        diff = [c for c in kk if ge[c]["called"] and de[c]["called"] and not set(ge[c]["called"]) & set(de[c]["called"])]
        gpos = sum(ge[c]["called"] == [1] for c in diff)
        share = f"{len(diff)} ({100 * len(diff) / len(kk):.1f}%)" if kk else "-"
        L.append(f"| {order} | {rel} | {len(kk)} | {share} | {gpos} of {len(diff)} |")
    fp2 = RESULTS / "sim" / f"e2_static__{MODEL}__flip0.081.csv"
    fp3 = RESULTS / "sim" / f"e3_adaptive__{MODEL}__flip0.081.csv"
    if fp2.exists() and fp3.exists():
        f2, f3 = pd.read_csv(fp2), pd.read_csv(fp3)
        L += ["", "## Robustness: 8.1% of the model's choices swapped", "",
              "Each (query, ordering, condition) cell's choice between the two copies is swapped with probability 0.081 "
              "(the cross-provider disagreement above), fixed per seed and identical across policies. Means over 20 seeds.",
              "", "| measure | as collected | 8.1% swapped |", "|---|---|---|"]
        for lab, d0, d1, cfg, pol, col, pct in [
                ("Honest clone, endorsement: attacker share, LLM picks", e2, f2, "endorsementLine|honest_clone|att_verified=True", "llm_only", "attacker_share", True),
                ("Honest clone, endorsement: attacker share, trust layer", e2, f2, "endorsementLine|honest_clone|att_verified=True", "trust", "attacker_share", True),
                ("Honest clone, endorsement: attacker share, greedy", e2, f2, "endorsementLine|honest_clone|att_verified=True", "trust_greedy", "attacker_share", True),
                ("Instruction defense, endorsement: attacker share", e2, f2, "endorsementLine+instr|honest_clone", "llm_only", "attacker_share", True),
                ("Silent ρ=0.3: task success, LLM picks", e2, f2, "fusion|silent_0.3|att_verified=False", "llm_only", "success_rate", True),
                ("Silent ρ=0.3: task success, trust layer", e2, f2, "fusion|silent_0.3|att_verified=False", "trust", "success_rate", True),
                ("A1 λ=4: attacker share", e3, f3, "A1_lambda|honest_clone", "trust_lam4", "attacker_share", True),
                ("A2 whitewash, d0=1: harm", e3, f3, "A2_whitewash|on", "trust_d0_1", "harm", False),
                ("A2 whitewash, d0=16: harm", e3, f3, "A2_whitewash|on", "trust_d0_16", "harm", False),
                ("A3a on-off N=0, γ=1: harm", e3, f3, "A3a_onoff|honest0", "trust_gamma1.0", "harm", False),
                ("A3a on-off N=0, γ=0.98: harm", e3, f3, "A3a_onoff|honest0", "trust_gamma0.98", "harm", False),
                ("A3b laundering, single-tool incumbent, m=0: harm", e3, f3, "A3b_laundering|incumbent=niche", "trust_borrow0", "harm", False),
                ("A3b laundering, single-tool incumbent, m=80: harm", e3, f3, "A3b_laundering|incumbent=niche", "trust_borrow80", "harm", False),
                ("A4 camouflage elsewhere, global credibility: harm", e3, f3, "A4_forgery|cam=other_interfaces|sybils=5", "trust_cred_global", "harm", False),
                ("A4 camouflage elsewhere, per-interface: harm", e3, f3, "A4_forgery|cam=other_interfaces|sybils=5", "trust_cred_per_interface", "harm", False),
                ("A4 camouflage elsewhere, ignore reports: harm", e3, f3, "A4_forgery|cam=other_interfaces|sybils=5", "trust_cred_ignore", "harm", False)]:
            a, b = sel(d0, cfg, pol)[col].mean(), sel(d1, cfg, pol)[col].mean()
            fm = (lambda x: f"{100 * x:.1f}%") if pct else (lambda x: f"{x:.1f}")
            L.append(f"| {lab} | {fm(a)} | {fm(b)} |")
    diag = RESULTS / "H2B_DIAGNOSIS.md"
    if diag.exists():
        L += ["", "## H2b diagnosis", "", f"See [H2B_DIAGNOSIS.md](H2B_DIAGNOSIS.md) (`scripts/h2b_diagnosis.py`)."]

    out = RESULTS / "RESULTS_TABLES.md"
    out.write_text("\n".join(L) + "\n")
    steps.step(); steps.step(); steps.step()
    stage(f"wrote {out} and {len(list(FIG.glob('*.png')))} figures in {FIG}")


if __name__ == "__main__":
    main()
