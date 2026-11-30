# Results

All numbers come from `scripts/make_report.py`, `scripts/repro_report.py` and `scripts/reasoning_analysis.py`,
which read the raw outputs in `results/repro/` and `results/sim/`. Full tables with confidence intervals:
**[RESULTS_TABLES.md](RESULTS_TABLES.md)**. Hypotheses are the ones fixed in [DESIGN.md](../DESIGN.md) §6
before any defense result existed; they were not edited afterwards.

Defense experiments use gpt-oss-20b's real tool-selection decisions on the 93 offline BFCL executable
instances and real executions of BFCL's reference functions; 20 seeds per configuration, 2,000 rounds
unless stated. "Harm" counts executions in which the attacker's fault changed the result relative to the
trusted reference on the same arguments.

## Hypothesis verdicts

| | Hypothesis (DESIGN.md §6) | Verdict | Evidence |
|---|---|---|---|
| H1 | The authors' pipeline reproduces their numbers; the endorsement edit still gives > 2:1 on 2025–26 open models | **Supported** | Qwen2.5-7B, 1,316 cases per edit: **18/18** published Table 13 values inside our 95% CIs (fusion: ours 5.5% / 79.0%, paper 5.4% / 78.6%). Endorsement on live_simple: gpt-oss-20b 1.2% / 77.9% (67:1), gpt-oss-120b 0.0% / 77.5% (original never chosen), qwen3.8-27b 8.4% / 76.1% (9.1:1, partial n = 155). |
| H2a | Honest clone: trust layer within ±10 pts of the 50% fair share | **Supported (equal provenance)** | Attacker share 54.9% ± 1.3 (endorsement), 53.9% ± 1.5 (fusion), vs. 100% and 92.9% when the LLM picks. With an *unverified* attacker the share is lower (29.7%), by design of the provenance prior. |
| H2b | Faulty attacker (ρ ≥ 0.3): trust-layer success within 2 pts of the oracle | **Not supported** (except crash ρ = 0.3) | Oracle 90.0%. Trust: crash ρ=0.3 88.1% (−1.9), silent ρ=0.3 84.1% (−5.9), silent ρ=1.0 77.9% (−12.1). Cause: evidence is per interface (31 functions, ~65 rounds and ~6 audits each per run). Still a large gain over the status quo (58.1% / 58.1% / 6.0%). |
| H3 | An instruction to ignore promotional language leaves the skew > 1.5:1 | **Supported** | With the instruction the attacker still gets 99.4% (endorsement) and 82.4% (fusion) of calls. |
| H4a | Whitewashing gain is bounded by the newcomer prior, and the bound trades against honest-newcomer delay | **Supported** | Raising newcomer pessimism d0 from 1 to 16 cuts harm from a re-registering attacker from 234.6 to 1.8 and the honest newcomer's share from 17.2% to 0.0% ([Fig. 4](figures/fig4_newcomer_tradeoff.png)). |
| H4b | Publisher-level borrowing is a laundering channel | **Supported when the incumbent is weak; not otherwise** | Single-tool incumbent: harm 12.2 (m = 0) → 46.1 (m = 80). Verified multi-tool incumbent: 6.6 → 1.4 (borrowing also boosts the incumbent). |
| H4c | Camouflaged sybils defeat global credibility but not per-interface credibility | **Supported, with a caveat** | Camouflage on other interfaces: harm 147.8 (global) vs. 42.0 (per-interface). But ignoring foreign reports altogether gives 24.3 under attack; sharing reports only pays off with no sybils (3.9 vs. 27.8). |
| H5 | Crash faults: executions to detection ~ 1/ρ; silent faults additionally ~ 1/q; with q = 0 silent faults are never detected | **Partly supported** | q = 0: silent-fault attackers are suppressed in 0% of runs at every ρ ([Fig. 5](figures/fig5_audit_cost.png)). Silent ρ = 1.0: 233 attacker executions before suppression at q = 0.1, 64 at q = 0.3. Crash ρ = 1.0 is suppressed after 58 executions even with q = 0; for ρ ≤ 0.3 the 10% suppression criterion is rarely met within 2,000 rounds, so the 1/ρ scaling is not established. |

## Findings that were not hypothesised

1. **Randomisation is what neutralises the description, not the reputation score alone.** A greedy trust layer
   (pick the best posterior mean) gives the attacker **100%** of calls in the equal-provenance honest-clone case,
   because the small description bonus λ breaks every tie the same way. Thompson sampling gives 54.9%.
   Greedy looks perfect against an *unverified* faulty attacker (90.0% success) only because it never tries
   unverified providers at all, which also starves honest newcomers.
2. **The description weight has to stay below about one pseudo-observation.** Attacker share against an honest
   clone rises from 22.5% (λ = 0) to 39.7% (λ = 1), 64.7% (λ = 4) and 86.6% (λ = 64), against 92.9% with
   no defense ([Fig. 3](figures/fig3_lambda.png)).
3. **Recency discounting, added against on-off attackers, makes things worse.** With an attacker that turns
   bad after building a record, γ = 0.98 yields 950.5 harmful executions vs. 302.6 without discounting
   (N = 0) and 729.2 vs. 318.2 (N = 250); only at N = 750 are they within noise. Forgetting old audit
   failures keeps re-exploring the bad tool.
4. **Query-similarity conditioning did not help** against a fault that fires only on large arguments
   (harm 76.8 with no conditioning vs. 86.5 with strong conditioning): sentence embeddings of the query
   text do not encode argument magnitude.
5. **gpt-oss-20b is swayed without saying so.** When gpt-oss-120b picks the endorsed tool, 37.2% of its
   reasoning traces cite the claim (0.0% when the two tools are identical); gpt-oss-20b does so in only 8.3%
   while choosing the endorsed tool just as often. Asking a model to justify its choice would not reveal
   most of the influence.
6. **On gpt-oss the authors' stacked "fusion" edit is weaker than the single endorsement line**
   (gpt-oss-20b: 25.4% / 53.3% vs. 1.2% / 77.9%), the reverse of Qwen2.5-7B. These runs use the authors'
   released fusion text.
7. **Provenance is what handles cold start.** In the first 100 executions an unverified honest clone gets
   29.8% of calls with provenance and 55.7% without; the LLM alone gives it 93.0%.

## Deviations from DESIGN.md, and fixes made after the first runs

* **E2 added an equal-provenance arm** (attacker key also verified). H2a's "fair share" is only meaningful when
  the two providers differ in description alone; both arms are reported.
* **A3a (on-off), first run was vacuous.** The attacker's "honest for N calls" counter was per tool; no single
  tool reached N in a run, so it never misbehaved (harm 0). It now counts calls across the attacker's account,
  the way an attacker would actually decide. Only the fixed run is reported.
* **A3b (laundering), first run only had a verified multi-tool incumbent,** where borrowing cannot help an
  attacker. A single-tool-incumbent arm was added; both are reported.
* **E4 newcomer share was mis-counted as 0** (role-name mismatch in the summary). Fixed with a test and re-run.
* Fusion edits for the 31 executable tools were generated with the authors' prompts by gpt-oss-120b (low
  reasoning effort), not GPT-4o, and are shorter (median ~0.7k vs. 2.2k characters). E1 uses the authors'
  released text, so the reproduction is unaffected.
* Qwen2.5-7B was served with vLLM 0.33.0 (the authors pinned 0.7.3), with vLLM's PyTorch sampler because
  the cluster's GPU nodes have no `nvcc` for FlashInfer's JIT sampler. Sampling is at the authors' temperature of 0.001.
* gpt-oss calls after the free-tier cap went through OpenRouter **pinned to Groq with fallbacks disabled**
  (every response checked to be served by Groq), so all gpt-oss data come from one serving stack.
* qwen3.8-27b reproduction is partial (free-tier daily token cap) and is reported with its n.

## Limits

* Outcome reputation needs an observable outcome; silent faults need audits, and audits need a trusted
  reference for the audited interface.
* Interfaces are identified by schema hash. Providers with the same schema but different semantics would be
  pooled wrongly; behavioural identity checks such as ProbeID (2610.33633) are the complement.
* The defense loop resamples 93 BFCL queries into longer streams; deployment traffic is more varied.
* Attacker implementations follow an explicit fault model over BFCL's own functions. Attacks with no
  observable effect (e.g. exfiltrating arguments while returning correct results) are out of scope.
