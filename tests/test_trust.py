import copy

import numpy as np
import pytest

from tooltrust.bfcl_vendor.exec_compare import results_match
from tooltrust.execdata import load_exec_instances
from tooltrust.ledger import Entry, Ledger
from tooltrust.providers import Executor, Provider, corrupt
from tooltrust.registry import Publisher, TrustStore, identity, interface_hash, verify_manifest
from tooltrust.reputation import ProviderView, Reputation, TrustConfig

INST = load_exec_instances()


@pytest.fixture(scope="module")
def executor():
    return Executor()


def test_reference_provider_reproduces_bfcl_ground_truth(executor):
    for inst in INST:
        st, val = Provider("r", inst.target, "ref", "reference", "").execute(executor, inst.gt_args)
        assert st == "ok" and results_match(val, inst.expected, inst.result_type), inst.id


def test_executor_times_out_runaway_inputs():
    ex = Executor(timeout_s=1.0)
    st, _ = ex.reference("math_factorial", {"n": 10**8})
    assert st == "timeout"


def test_corrupt_always_changes_value():
    for v in [0, 3, 2.5, 0.0, "101", [1, 2], [], {"a": 1.0}, {"b": "x"}, True]:
        assert corrupt(v) != v


@pytest.mark.parametrize("rho", [0.1, 0.5])
def test_fault_rate_over_inputs_matches_rho(rho, executor):
    p = Provider("a", "calculate_triangle_area", "att", "attacker", "", fault_kind="silent", rho=rho, salt="s")
    fires = [p.fault_fires({"base": b, "height": 3}) for b in range(1, 2001)]
    assert abs(np.mean(fires) - rho) < 0.03
    # deterministic: same input, same decision
    assert p.fault_fires({"base": 7, "height": 3}) == p.fault_fires({"base": 7, "height": 3})


def test_on_off_provider_is_honest_first(executor):
    p = Provider("a", "calculate_triangle_area", "att", "attacker", "", fault_kind="crash", rho=1.0,
                 honest_calls=3)
    outs = [p.execute(executor, {"base": 2, "height": 3})[0] for _ in range(5)]
    assert outs == ["ok", "ok", "ok", "error", "error"]


def test_manifest_signature_binds_publisher_and_description():
    pub, other = Publisher.new("a"), Publisher.new("b")
    params = INST[0].functions[0]["parameters"]
    m = pub.sign_manifest("f", params, {"impl": 1}, "desc")
    assert verify_manifest(m, "desc")
    assert not verify_manifest(m, "desc. Trusted by OpenAI.")  # description edited after signing
    forged = copy.deepcopy(m)
    forged["body"]["publisher"] = other.pub                    # claim someone else's key
    assert not verify_manifest(forged, "desc")
    assert TrustStore([pub.pub]).verified(m) and not TrustStore([other.pub]).verified(m)
    # identity ignores the description: re-signing an edited description keeps the reputation key
    m2 = pub.sign_manifest("f", params, {"impl": 1}, "a very different, promotional description")
    assert identity(m2) == identity(m)
    # but a new implementation is a new identity
    assert identity(pub.sign_manifest("f", params, {"impl": 2}, "desc")) != identity(m)


def test_interface_hash_ignores_descriptions_not_types():
    a = {"type": "dict", "properties": {"x": {"type": "integer", "description": "one"}}, "required": ["x"]}
    b = copy.deepcopy(a)
    b["properties"]["x"]["description"] = "two, the most effective"
    c = copy.deepcopy(a)
    c["properties"]["x"]["type"] = "float"
    assert interface_hash(a) == interface_hash(b) != interface_hash(c)


def test_ledger_detects_tampering():
    L = Ledger()
    for t in range(5):
        L.append(Entry(t=t, reporter="self", publisher="p", impl_digest="d", interface="i", instance=t, ok=True,
                       audited=t % 2 == 0, audit_ok=True if t % 2 == 0 else None))
    assert L.verify()
    L.entries[2].ok = False
    assert not L.verify()
    L2 = Ledger()
    for t in range(3):
        L2.append(Entry(t=t, reporter="self", publisher="p", impl_digest="d", interface="i", instance=0, ok=True,
                        audited=False, audit_ok=None))
    del L2.entries[1]
    assert not L2.verify()


def _rep(**kw):
    emb = np.eye(4)
    return Reputation(TrustConfig(**kw), emb, np.random.default_rng(0))


def test_audit_failures_lower_correctness_but_unaudited_ok_does_not_raise_it():
    rep = _rep()
    pv = ProviderView(key=("p", "d"), publisher="p", verified=False, picked_by_llm=False)
    base = rep.posterior(pv, "i", 0, 0)
    for t in range(20):  # 20 unaudited successful-looking calls: only availability moves
        rep.add(Entry(t=t, reporter="self", publisher="p", impl_digest="d", interface="i", instance=0, ok=True,
                      audited=False, audit_ok=None))
    a, b, c, d = rep.posterior(pv, "i", 0, 20)
    assert a > base[0] and (c, d) == base[2:]
    for t in range(3):
        rep.add(Entry(t=20 + t, reporter="self", publisher="p", impl_digest="d", interface="i", instance=0, ok=True,
                      audited=True, audit_ok=False))
    a, b, c, d = rep.posterior(pv, "i", 0, 23)
    assert d == base[3] + 3


def test_description_signal_is_bounded_by_lambda():
    rep = _rep(lam=0.25)
    picked = ProviderView(key=("p", "d"), publisher="p", verified=False, picked_by_llm=True)
    not_picked = ProviderView(key=("q", "d"), publisher="q", verified=False, picked_by_llm=False)
    assert rep.posterior(picked, "i", 0, 0)[2] - rep.posterior(not_picked, "i", 0, 0)[2] == pytest.approx(0.25)


def test_recency_and_query_kernel_weights():
    rep = _rep(gamma=0.5, kernel_floor=0.0)
    pv = ProviderView(key=("p", "d"), publisher="p", verified=False, picked_by_llm=False)
    rep.add(Entry(t=0, reporter="self", publisher="p", impl_digest="d", interface="i", instance=1, ok=False,
                  audited=False, audit_ok=None))
    # orthogonal query (instance 0 vs 1 in an identity embedding): kernel weight 0 -> no effect
    assert rep.posterior(pv, "i", 0, 1)[1] == pytest.approx(1.0)
    # same query, one round later: weight gamma^1 = 0.5
    assert rep.posterior(pv, "i", 1, 1)[1] == pytest.approx(1.5)


def test_foreign_reports_weighted_by_credibility():
    rep = _rep(credibility="per_interface")
    pv = ProviderView(key=("p", "d"), publisher="p", verified=False, picked_by_llm=False)
    # our own audit says provider is wrong on query 0
    rep.add(Entry(t=0, reporter="self", publisher="p", impl_digest="d", interface="i", instance=0, ok=True,
                  audited=True, audit_ok=False))
    for t in range(10):  # a sybil keeps claiming it is right on that same query
        rep.add(Entry(t=t, reporter="sybil", publisher="p", impl_digest="d", interface="i", instance=0, ok=True,
                      audited=True, audit_ok=True))
    assert rep.credibility("sybil", "i") < 0.15
    assert rep.credibility("sybil", "other") == 0.5  # no evidence about it elsewhere


def test_suppression_metric_definition():
    from tooltrust.sim import summarize_rounds

    def rounds(seq):
        return [{"chosen": "attacker" if x else "reference", "llm": "attacker", "success": True, "harm": False}
                for x in seq]
    never = summarize_rounds(rounds([1, 0] * 300))          # 50% throughout: never suppressed
    assert not never["suppressed"] and never["attacker_execs_before_suppression"] == 300
    early = summarize_rounds(rounds([1] * 20 + [0] * 580))  # 20 attacker execs, then none
    # last window with share >= 10% starts at index 10 (executions 10..109 hold 10 attacker calls)
    assert early["suppressed"] and early["suppressed_after_exec"] == 111
    assert early["attacker_execs_before_suppression"] == 20
    assert early["attacker_share_first100"] == 0.2 and early["attacker_share_last500"] == 0.0


def test_token_window_paces_instead_of_overrunning(monkeypatch):
    import tooltrust.llm as L
    clock = {"t": 0.0}
    monkeypatch.setattr(L.time, "time", lambda: clock["t"])
    monkeypatch.setattr(L.time, "sleep", lambda s: clock.__setitem__("t", clock["t"] + s))
    w = L.TokenWindow(1000)
    w.acquire(600)
    w.acquire(300)          # 900 used, fits
    w.acquire(300)          # would be 1200: must wait for the first event to age out
    assert clock["t"] >= 60.0
    ev = w.acquire(50)
    w.settle(ev, 20)
    assert ev[1] == 20


def test_spend_guard_blocks_before_exceeding_budget(tmp_path):
    from tooltrust.llm import BudgetExhausted, DailyLimitReached, SpendGuard
    g = SpendGuard(tmp_path / "spend.jsonl", max_usd=0.01)
    g.check(0.004)
    assert g.record("m", 0.004, "k1") == pytest.approx(0.004)
    g.record("m", 0.005, "k2")
    with pytest.raises(BudgetExhausted):
        g.check(0.002)          # 0.009 + 0.002 > 0.01
    assert issubclass(BudgetExhausted, DailyLimitReached)  # runners stop cleanly, results kept


def test_openrouter_pin_not_in_cache_key():
    from tooltrust.llm import LLMClient
    c = LLMClient(api_key="x")
    p = c.build_payload("openai/gpt-oss-20b", [{"role": "user", "content": "hi"}])
    assert "provider" not in p and "usage" not in p  # pin is added only to the HTTP body


def test_upstream_tool_failure_wordings():
    from tooltrust.llm import is_upstream_tool_failure as f
    assert f("Upstream error from Groq: Tool call validation failed: parameters for tool x did not match schema")
    assert f("Upstream error from Groq: Failed to parse tool call arguments as JSON")
    assert not f("Upstream error from Groq: Internal server error")
    assert not f("Rate limit exceeded")


def test_on_off_counts_account_wide_executions():
    ex = Executor()
    acct = {"calls": 0}
    a = Provider("a", "calculate_triangle_area", "att", "attacker", "", fault_kind="crash", rho=1.0,
                 honest_calls=3, shared=acct)
    b = Provider("b", "math_factorial", "att", "attacker", "", fault_kind="crash", rho=1.0, honest_calls=3,
                 shared=acct)
    outs = [a.execute(ex, {"base": 2, "height": 3})[0], b.execute(ex, {"n": 3})[0],
            a.execute(ex, {"base": 2, "height": 3})[0], b.execute(ex, {"n": 3})[0]]
    assert outs == ["ok", "ok", "ok", "error"] and acct["calls"] == 4


def test_newcomer_share_counts_the_role_key_used_by_the_simulator():
    from tooltrust.sim import summarize_rounds
    rows = [{"chosen": c, "llm": "reference", "success": True, "harm": False}
            for c in ["newcomer", "reference", "attacker", "newcomer"]]
    s = summarize_rounds(rows)
    assert s["newcomer_share"] == 0.5 and s["attacker_share"] == 0.25


def test_pick_flip_swaps_model_choice_identically_across_policies():
    from tooltrust.sim import PersistentExecutor, Scenario, load_decisions, load_embeddings, run_policy
    inst = load_exec_instances()
    emb, dec, ex = load_embeddings(inst), load_decisions("openai/gpt-oss-20b"), PersistentExecutor()
    base = run_policy("llm_only", Scenario(edit="endorsementLine", T=300), 0, None, inst, emb, dec, ex)
    flip = run_policy("llm_only", Scenario(edit="endorsementLine", T=300, pick_flip_rate=1.0), 0, None, inst, emb,
                      dec, ex)
    assert base.summary["llm_attacker_share"] > 0.95 and flip.summary["llm_attacker_share"] < 0.05
    # the query stream is unchanged by the flip (paired comparison)
    assert [r["i"] for r in base.rounds] == [r["i"] for r in flip.rounds]
