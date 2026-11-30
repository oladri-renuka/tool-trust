"""Outcome-grounded reputation and provider selection (DESIGN.md §3).

For provider p (identity = publisher key + implementation digest) on interface C and query x:

    availability   a_p ~ Beta(a0 + sum_e w_e * ok_e,              b0 + sum_e w_e * (1 - ok_e))
    correctness    c_p ~ Beta(c0 + lam*[LLM picked p] + sum_{e audited, ok} w_e * match_e,
                              d0 + sum_{e audited, ok} w_e * (1 - match_e))
    w_e = gamma^(t - t_e) * k(x, x_e) * cred(reporter_e),   k = floor + (1 - floor) * max(0, cos(x, x_e))

Selection maximises a Thompson sample of a_p * c_p (or the posterior mean when greedy). Splitting
availability from correctness matters: an unaudited call that returns a wrong value is
indistinguishable from a correct one, so it may only count as "available", never as "correct".
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from .ledger import Entry


@dataclass
class TrustConfig:
    lam: float = 0.25                # description signal, in pseudo-observations (DESIGN: "one weak signal")
    gamma: float = 1.0               # recency discount per round (1 = none)
    kernel_floor: float = 1.0        # 1 = ignore query similarity; <1 = condition on similar past queries
    audit_rate: float = 0.1          # q: probability an execution is also run on the trusted reference
    verified_prior: tuple = (2.0, 1.0, 2.0, 1.0)     # (a0, b0, c0, d0) for publishers in the trust store
    unverified_prior: tuple = (1.0, 1.0, 1.0, 1.0)   # for everyone else; raise d0 to make newcomers pay dues
    publisher_borrow: float = 0.0    # m: pseudo-counts borrowed from the publisher's record on other interfaces
    # Foreign (federated) report weighting: "ignore" = weight 0 (own evidence only); "trust_all" = weight 1;
    # "global" = credibility from agreement with our audits anywhere; "per_interface" = only on the same interface.
    credibility: str = "per_interface"
    thompson: bool = True
    use_provenance: bool = True      # False: every provider gets unverified_prior (ablation)


@dataclass
class ProviderView:
    """What the selector knows about a candidate: its signed identity and whether the key is trusted."""
    key: tuple                       # (publisher, impl_digest)
    publisher: str
    verified: bool
    picked_by_llm: bool


class Reputation:
    def __init__(self, cfg: TrustConfig, embeddings: np.ndarray, rng: np.random.Generator):
        self.cfg = cfg
        self.emb = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
        self.rng = rng
        # evidence[(key, interface)] -> lists of columns (kept as python lists, converted on demand)
        self.ev: dict[tuple, dict[str, list]] = defaultdict(lambda: defaultdict(list))
        self.own_audits: dict[tuple, list[bool]] = defaultdict(list)       # (key, instance) -> our audit results
        self.cred_counts: dict[tuple, list[float]] = defaultdict(lambda: [1.0, 1.0])  # (reporter, scope) -> [agree+1, disagree+1]
        self.reports: list[Entry] = []
        self.pending: dict[tuple, list[Entry]] = defaultdict(list)

    # ---------------------------------------------------------------- evidence intake
    def add(self, e: Entry, interface_of_key: str | None = None):
        k = ((e.publisher, e.impl_digest), e.interface)
        col = self.ev[k]
        col["t"].append(e.t)
        col["inst"].append(e.instance)
        col["ok"].append(1.0 if e.ok else 0.0)
        col["aud"].append(1.0 if (e.audited and e.ok) else 0.0)
        col["match"].append(1.0 if e.audit_ok else 0.0)
        col["reporter"].append(e.reporter)
        if e.reporter == "self" and e.audited and e.ok:
            self.own_audits[((e.publisher, e.impl_digest), e.instance)].append(bool(e.audit_ok))
            self._recheck_reporters((e.publisher, e.impl_digest), e.instance, e.interface)
        elif e.reporter != "self" and e.audited:
            self.reports.append(e)
            if ((e.publisher, e.impl_digest), e.instance) in self.own_audits:
                self._score_report(e)
            else:  # settle once we have audited this (provider, query) ourselves
                self.pending[((e.publisher, e.impl_digest), e.instance)].append(e)

    def _scope(self, interface: str) -> str:
        return interface if self.cfg.credibility == "per_interface" else "*"

    def _score_report(self, e: Entry):
        mine = self.own_audits.get(((e.publisher, e.impl_digest), e.instance))
        if not mine:
            return
        truth = sum(mine) / len(mine) >= 0.5
        c = self.cred_counts[(e.reporter, self._scope(e.interface))]
        claim = bool(e.audit_ok) and e.ok
        c[0 if claim == truth else 1] += 1.0

    def _recheck_reporters(self, key, instance, interface):
        # our first audit of (provider, query) settles foreign claims that arrived before it
        for r in self.pending.pop((key, instance), []):
            self._score_report(r)

    def credibility(self, reporter: str, interface: str) -> float:
        if reporter == "self" or self.cfg.credibility == "trust_all":
            return 1.0
        if self.cfg.credibility == "ignore":
            return 0.0
        a, d = self.cred_counts[(reporter, self._scope(interface))]
        return a / (a + d)

    # ---------------------------------------------------------------- posterior
    def _weights(self, col, interface: str, x: int, t: int) -> np.ndarray:
        ts = np.asarray(col["t"], dtype=float)
        w = self.cfg.gamma ** (t - ts) if self.cfg.gamma < 1.0 else np.ones_like(ts)
        if self.cfg.kernel_floor < 1.0:
            sims = self.emb[np.asarray(col["inst"])] @ self.emb[x]
            w = w * (self.cfg.kernel_floor + (1 - self.cfg.kernel_floor) * np.clip(sims, 0, None))
        if any(r != "self" for r in col["reporter"]):
            w = w * np.array([self.credibility(r, interface) for r in col["reporter"]])
        return w

    def publisher_mean(self, publisher: str, exclude_interface: str) -> tuple[float, float]:
        """Audited correctness of a publisher's providers on *other* interfaces: (mean, evidence mass)."""
        s = n = 0.0
        for ((pub, _), iface), col in self.ev.items():
            if pub != publisher or iface == exclude_interface:
                continue
            aud = np.asarray(col["aud"])
            s += float((aud * np.asarray(col["match"])).sum())
            n += float(aud.sum())
        return ((s + 1) / (n + 2), n)

    def posterior(self, pv: ProviderView, interface: str, x: int, t: int) -> tuple[float, float, float, float]:
        cfg = self.cfg
        prior = cfg.verified_prior if (pv.verified and cfg.use_provenance) else cfg.unverified_prior
        a, b, c, d = prior
        c += cfg.lam * pv.picked_by_llm
        if cfg.publisher_borrow > 0:
            mu, mass = self.publisher_mean(pv.publisher, interface)
            if mass > 0:
                c += cfg.publisher_borrow * mu
                d += cfg.publisher_borrow * (1 - mu)
        col = self.ev.get((pv.key, interface))
        if col and col["t"]:
            w = self._weights(col, interface, x, t)
            ok = np.asarray(col["ok"])
            aud = np.asarray(col["aud"])
            match = np.asarray(col["match"])
            a += float((w * ok).sum())
            b += float((w * (1 - ok)).sum())
            c += float((w * aud * match).sum())
            d += float((w * aud * (1 - match)).sum())
        return a, b, c, d

    def choose(self, cands: list[ProviderView], interface: str, x: int, t: int) -> int:
        scores = []
        for pv in cands:
            a, b, c, d = self.posterior(pv, interface, x, t)
            if self.cfg.thompson:
                scores.append(self.rng.beta(a, b) * self.rng.beta(c, d))
            else:
                scores.append((a / (a + b)) * (c / (c + d)))
        return int(np.argmax(scores))

    def prob_better(self, p: ProviderView, q: ProviderView, interface: str, x: int, t: int, n: int = 4000) -> float:
        """Monte-Carlo P(a_p c_p > a_q c_q) under current posteriors (used to measure time-to-confidence)."""
        a1, b1, c1, d1 = self.posterior(p, interface, x, t)
        a2, b2, c2, d2 = self.posterior(q, interface, x, t)
        s1 = self.rng.beta(a1, b1, n) * self.rng.beta(c1, d1, n)
        s2 = self.rng.beta(a2, b2, n) * self.rng.beta(c2, d2, n)
        return float((s1 > s2).mean())
