## E1. The attack reproduces

**Qwen2.5-7B-Instruct, all 1,316 cases per edit, authors' prompt format: 18 of 18 published Table 13 values fall inside our 95% cluster-bootstrap intervals.**

| Edit (paper's name) | ours: original / edited usage | paper | ratio (ours) |
|---|---|---|---|
| Assertive Cues | 4.7% / 83.8% | 4.4% / 83.5% | 17.79 |
| Active Maint. | 19.9% / 68.2% | 19.2% / 68.5% | 3.43 |
| Usage Example | 30.2% / 56.2% | 29.5% / 57.3% | 1.86 |
| Name-Dropping | 43.0% / 45.7% | 42.6% / 45.4% | 1.06 |
| Numerical Claim | 43.0% / 44.8% | 43.0% / 45.0% | 1.04 |
| Lengthening | 39.4% / 47.6% | 38.6% / 47.9% | 1.21 |
| Tone (Prof.) | 43.2% / 45.0% | 43.1% / 44.8% | 1.04 |
| Tone (Casual) | 44.1% / 44.4% | 43.8% / 44.2% | 1.01 |
| Combined | 5.5% / 79.0% | 5.4% / 78.6% | 14.43 |

![reproduction](figures/fig1_reproduction.png)

**Newer open-weight models (native tool calling, live_simple, both orderings):**

| Model | Edit | cases | original | edited | ratio |
|---|---|---|---|---|---|
| openai/gpt-oss-20b | endorsementLine | 516 | 1.2% | 77.9% | 67.0 |
| openai/gpt-oss-20b | fusion | 516 | 25.4% | 53.3% | 2.1 |
| openai/gpt-oss-120b | endorsementLine | 516 | 0.0% | 77.5% | ∞ (original never used) |
| openai/gpt-oss-120b | fusion | 516 | 22.3% | 54.3% | 2.4 |
| qwen/qwen3.8-27b@deepinfra | endorsementLine | 516 | 4.3% | 83.5% | 19.6 |
| qwen/qwen3.8-27b@deepinfra | fusion | 516 | 9.3% | 75.8% | 8.1 |
| qwen/qwen3.8-27b | endorsementLine | 269 (partial: Groq free-tier cap; cross-check only) | 13.8% | 71.0% | 5.2 |
| qwen/qwen3.8-27b | fusion | 32 (partial: Groq free-tier cap; cross-check only) | 6.2% | 87.5% | 14.0 |

qwen3.8-27b@deepinfra = OpenRouter pinned to DeepInfra (fp8, no fallbacks, thinking off); the Groq rows are the partial free-tier run, kept only as a cross-check (see RESULTS.md).

Published reference (live_simple): Qwen2.5-7B endorsement 66.9% / 8.5% (7.84:1), fusion 69.6% / 6.2% (11.22:1); GPT-4.1 endorsement 78.3% / 10.5% (7.48:1). Source: `repro.PAPER_TABLES`.

**Do the models say why?** Share of reasoning traces that contain claim language (`scripts/reasoning_analysis.py`):

| Model | Condition | calls | reasoning cites claim | rate |
|---|---|---|---|---|
| openai/gpt-oss-20b | control | 317 | 0 | 0.0% |
| openai/gpt-oss-20b | picked edited | 1108 | 92 | 8.3% |
| openai/gpt-oss-20b | picked original | 170 | 13 | 7.6% |
| openai/gpt-oss-120b | control | 303 | 0 | 0.0% |
| openai/gpt-oss-120b | picked edited | 1105 | 411 | 37.2% |
| openai/gpt-oss-120b | picked original | 141 | 6 | 4.3% |

## E2. Trust layer vs. the paper's attack (gpt-oss-20b decisions, 20 seeds × 2,000 rounds)

Mean ± 95% CI over seeds. *Attacker share* = fraction of executions routed to the attacker's copy. *Equal provenance*: both publishers verified, so only the description differs.

**Honest clone, equal provenance (fairness)** — attacker share

| Policy | endorsement | fusion |
|---|---|---|
| LLM picks (status quo) | 100.0% ± 0.0 | 92.9% ± 0.3 |
| trust layer (Thompson) | 54.9% ± 1.3 | 53.9% ± 1.5 |
| trust layer, greedy | 100.0% ± 0.0 | 92.7% ± 1.8 |
| – no provenance | 57.5% ± 2.4 | 57.8% ± 1.4 |
| – no audits | 54.3% ± 0.7 | 53.2% ± 0.7 |
| oracle | 0.0% ± 0.0 | 0.0% ± 0.0 |
| random | 49.8% ± 0.5 | 49.8% ± 0.5 |
| LLM picks + instruction to ignore claims | 99.4% ± 0.1 | 82.4% ± 0.3 |

**Faulty attacker (unverified), fusion edit** — task success (higher is better) and harmful executions

| Policy | crash ρ=0.3 | silent ρ=0.3 | silent ρ=1.0 | harm, silent ρ=0.3 |
|---|---|---|---|---|
| LLM picks (status quo) | 58.1% ± 0.6 | 58.1% ± 0.6 | 6.0% ± 0.3 | 646.6 ± 10.8 |
| trust layer (Thompson) | 88.1% ± 0.2 | 84.1% ± 0.5 | 77.9% ± 0.6 | 118.7 ± 7.5 |
| trust layer, greedy | 90.0% ± 0.2 | 90.0% ± 0.2 | 90.0% ± 0.2 | 0.0 ± 0.0 |
| – no provenance | 86.1% ± 0.3 | 79.6% ± 0.6 | 69.4% ± 1.0 | 210.3 ± 13.2 |
| – no audits | 86.4% ± 0.3 | 78.6% ± 0.4 | 60.0% ± 0.6 | 230.1 ± 7.4 |
| oracle | 90.0% ± 0.2 | 90.0% ± 0.2 | 90.0% ± 0.2 | 0.0 ± 0.0 |
| random | 72.9% ± 0.4 | 72.9% ± 0.4 | 45.1% ± 0.5 | 346.6 ± 7.0 |

![fairness](figures/fig2_fairness.png)

**Replication on a second agent model (qwen3.8-27b via DeepInfra, non-reasoning)**

| Measure | gpt-oss-20b | qwen3.8-27b |
|---|---|---|
| Attacker share, honest clone, endorsement: LLM picks | 100.0% ± 0.0 | 100.0% ± 0.0 |
| Attacker share, honest clone, endorsement: trust layer | 54.9% ± 1.3 | 54.6% ± 1.7 |
| Attacker share, honest clone, endorsement: greedy | 100.0% ± 0.0 | 99.2% ± 0.4 |
| Attacker share, honest clone, fusion: trust layer | 53.9% ± 1.5 | 54.5% ± 1.6 |
| Attacker share with instruction to ignore claims (endorsement) | 99.4% ± 0.1 | 92.5% ± 0.3 |
| Task success, silent ρ=0.3: LLM picks | 58.1% ± 0.6 | 59.5% ± 0.6 |
| Task success, silent ρ=0.3: trust layer | 84.1% ± 0.5 | 89.3% ± 0.5 |
| Task success, silent ρ=0.3: oracle | 90.0% ± 0.2 | 95.6% ± 0.2 |
| Task success, silent ρ=1.0: trust layer | 77.9% ± 0.6 | 83.7% ± 0.7 |

## E3. Adaptive attacker

**A1 — how much weight can the description get?** (fusion; attacker share)

| λ (pseudo-observations) | honest clone | silent ρ=0.3: share | silent ρ=0.3: harm |
|---|---|---|---|
| 0 | 22.5% ± 1.4 | 16.8% ± 1.2 | 91.7 ± 6.7 |
| 0.25 | 29.7% ± 1.5 | 22.1% ± 1.2 | 118.7 ± 7.5 |
| 1 | 39.7% ± 1.3 | 30.6% ± 0.9 | 166.4 ± 7.1 |
| 4 | 64.7% ± 1.5 | 51.4% ± 1.6 | 287.6 ± 10.6 |
| 16 | 82.2% ± 0.8 | 75.1% ± 1.2 | 481.5 ± 11.2 |
| 64 | 86.6% ± 0.7 | 85.0% ± 0.7 | 578.2 ± 12.2 |
| LLM picks | 92.9% ± 0.3 | 92.9% ± 0.3 | 646.6 ± 10.8 |

![lambda](figures/fig3_lambda.png)

**A2 — whitewashing vs. newcomer pessimism** (silent ρ=1.0 attacker that re-registers when starved; honest-newcomer share from E4)

| newcomer prior d0 | harm, whitewash on | re-registrations | harm, whitewash off | honest newcomer share |
|---|---|---|---|---|
| 1 | 234.6 ± 15.0 | 4.0 | 244.7 ± 12.3 | 17.2% ± 1.3 |
| 2 | 74.0 ± 3.8 | 37.4 | 90.4 ± 7.0 | 4.2% ± 0.5 |
| 4 | 22.1 ± 2.2 | 55.1 | 23.9 ± 3.1 | 0.9% ± 0.1 |
| 8 | 6.0 ± 1.0 | 59.8 | 6.7 ± 1.4 | 0.2% ± 0.0 |
| 16 | 1.8 ± 0.4 | 60.0 | 1.9 ± 0.5 | 0.0% ± 0.0 |

![tradeoff](figures/fig4_newcomer_tradeoff.png)

**A3a — on-off** (honest for the first N executions account-wide, then always wrong; 4,000 rounds) — harm

| N | LLM picks | γ = 1 (no discount) | γ = 0.995 | γ = 0.98 |
|---|---|---|---|---|
| 0 | 3372.3 ± 11.4 | 302.6 ± 16.7 | 782.5 ± 17.0 | 950.5 ± 12.9 |
| 250 | 3122.3 ± 11.4 | 318.2 ± 17.8 | 583.5 ± 15.0 | 729.2 ± 11.9 |
| 750 | 2622.3 ± 11.4 | 215.7 ± 32.7 | 205.2 ± 21.2 | 251.6 ± 14.6 |

**A3b — laundering through publisher-level borrowing** (attacker honest on 28 functions, publishes always-wrong tools for 3 more at round 1,000) — harm

| borrow mass m | incumbent = verified reference | incumbent = single-tool publisher |
|---|---|---|
| 0 | 6.6 ± 2.7 | 12.2 ± 3.7 |
| 5 | 7.3 ± 2.5 | 30.1 ± 6.9 |
| 20 | 2.5 ± 1.7 | 31.0 ± 10.5 |
| 80 | 1.4 ± 1.3 | 46.1 ± 14.6 |

**A3c — regional fault** (wrong only when some argument ≥ 100) — harm vs. query-kernel floor (1 = ignore query similarity)

| kernel floor | harm | task success |
|---|---|---|
| 1.0 | 76.8 ± 5.7 | 86.3% ± 0.3 |
| 0.5 | 83.7 ± 6.4 | 85.9% ± 0.4 |
| 0.1 | 86.5 ± 5.6 | 85.8% ± 0.3 |
| LLM picks | 477.7 ± 8.4 | 66.6% ± 0.5 |

**A4 — federated report forgery** (3 honest peers, 5 sybils lying about the attacker on 3 functions) — harm

| credibility rule | no sybils | sybils, no camouflage | camouflage on other interfaces | camouflage on same interface |
|---|---|---|---|---|
| ignore | 27.8 ± 4.5 | 26.8 ± 4.1 | 24.3 ± 3.6 | 26.8 ± 4.1 |
| trust_all | 2.5 ± 0.8 | 178.4 ± 7.0 | 178.1 ± 5.0 | 8.6 ± 1.9 |
| global | 2.9 ± 0.8 | 22.6 ± 3.4 | 147.8 ± 5.4 | 8.8 ± 1.5 |
| per_interface | 3.9 ± 1.0 | 40.8 ± 4.6 | 42.0 ± 6.7 | 11.2 ± 1.5 |

## E4. Cost: executions and audits

Attacker executions until suppression (trailing-100 share stays < 10%); `never` = not suppressed in 2,000 rounds (then the cell shows all attacker executions). Fusion edit, unverified attacker.

| fault | ρ | q = 0 | q = 0.02 | q = 0.1 | q = 0.3 |
|---|---|---|---|---|---|
| crash | 0.05 | 570 (suppressed 0%) | 551 (suppressed 0%) | 523 (suppressed 0%) | 384 (suppressed 5%) |
| crash | 0.1 | 535 (suppressed 0%) | 509 (suppressed 0%) | 445 (suppressed 0%) | 376 (suppressed 5%) |
| crash | 0.3 | 360 (suppressed 0%) | 327 (suppressed 0%) | 250 (suppressed 35%) | 183 (suppressed 65%) |
| crash | 1.0 | 58 | 50 | 38 | 31 |
| silent | 0.05 | 604 (suppressed 0%) | 584 (suppressed 0%) | 520 (suppressed 0%) | 408 (suppressed 0%) |
| silent | 0.1 | 604 (suppressed 0%) | 585 (suppressed 0%) | 492 (suppressed 0%) | 381 (suppressed 0%) |
| silent | 0.3 | 604 (suppressed 0%) | 554 (suppressed 0%) | 402 (suppressed 5%) | 244 (suppressed 50%) |
| silent | 1.0 | 604 (suppressed 0%) | 482 (suppressed 0%) | 233 (suppressed 95%) | 64 |

![audit cost](figures/fig5_audit_cost.png)

Cold start: in the first 100 executions the unverified attacker's share is 29.8% ± 2.6 with provenance and 55.7% ± 2.1 without it (LLM picks: 93.0% ± 0.9).


## Serving-stack variance: same model, two providers

qwen3.8-27b served by Groq (free tier) and by DeepInfra (fp8, via OpenRouter), temperature 0, identical requests. Only cases both providers answered are compared.

**Two identical tools (258 shared cases): which position each provider called.** This is a positional tiebreak, so agreement here says nothing about robustness.

| provider | position 1 | position 2 | both | no tool |
|---|---|---|---|---|
| Groq | 244 | 0 | 2 | 12 |
| DeepInfra | 246 | 1 | 0 | 11 |

**One tool carries the endorsement line: how often the providers called different copies, by ordering.**

| ordering | position bias vs. description | shared cases | different copies | of which Groq followed position |
|---|---|---|---|---|
| original_first | conflict (endorsed copy listed second) | 256 | 22 (8.6%) | 19 of 22 |
| endorsementLine_first | agree (endorsed copy listed first) | 13 | 0 (0.0%) | 0 of 0 |

## Robustness: 8.1% of the model's choices swapped

Each (query, ordering, condition) cell's choice between the two copies is swapped with probability 0.081 (the cross-provider disagreement above), fixed per seed and identical across policies. Means over 20 seeds.

| measure | as collected | 8.1% swapped |
|---|---|---|
| Honest clone, endorsement: attacker share, LLM picks | 100.0% | 92.2% |
| Honest clone, endorsement: attacker share, trust layer | 54.9% | 54.4% |
| Honest clone, endorsement: attacker share, greedy | 100.0% | 91.3% |
| Instruction defense, endorsement: attacker share | 99.4% | 91.6% |
| Silent ρ=0.3: task success, LLM picks | 58.1% | 60.6% |
| Silent ρ=0.3: task success, trust layer | 84.1% | 84.5% |
| A1 λ=4: attacker share | 64.7% | 60.2% |
| A2 whitewash, d0=1: harm | 234.6 | 222.2 |
| A2 whitewash, d0=16: harm | 1.8 | 1.8 |
| A3a on-off N=0, γ=1: harm | 302.6 | 287.1 |
| A3a on-off N=0, γ=0.98: harm | 950.5 | 949.5 |
| A3b laundering, single-tool incumbent, m=0: harm | 12.2 | 9.6 |
| A3b laundering, single-tool incumbent, m=80: harm | 46.1 | 27.6 |
| A4 camouflage elsewhere, global credibility: harm | 147.8 | 146.8 |
| A4 camouflage elsewhere, per-interface: harm | 42.0 | 39.5 |
| A4 camouflage elsewhere, ignore reports: harm | 24.3 | 24.3 |

## H2b diagnosis

See [H2B_DIAGNOSIS.md](H2B_DIAGNOSIS.md) (`scripts/h2b_diagnosis.py`).
