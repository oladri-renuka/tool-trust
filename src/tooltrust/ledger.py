"""Append-only, hash-chained execution ledger.

Entries are written by the *executor* (the agent's own runtime), never by a tool, so a tool cannot
report its own success. Each entry commits to the previous entry's hash; ``verify()`` detects any
edit, insertion, or deletion. In the federated setting peers' entries additionally carry an
ed25519 signature by the reporting agent's key; the signature authenticates *who* reported, not
*whether* the report is true. Truthfulness is handled by reporter credibility (reputation.py).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

GENESIS = "0" * 64


@dataclass
class Entry:
    t: int
    reporter: str              # agent id ("self" for our own executor)
    publisher: str             # provider identity part 1: publisher key
    impl_digest: str           # provider identity part 2: implementation digest
    interface: str
    instance: int              # index of the query (for the query kernel)
    ok: bool                   # executed without error/timeout
    audited: bool
    audit_ok: bool | None      # result matched the trusted reference on the same args (None if not audited)
    prev: str = ""
    hash: str = ""

    def body(self) -> dict:
        d = asdict(self)
        d.pop("hash")
        return d


class Ledger:
    def __init__(self):
        self.entries: list[Entry] = []

    def append(self, e: Entry) -> Entry:
        e.prev = self.entries[-1].hash if self.entries else GENESIS
        e.hash = hashlib.sha256(json.dumps(e.body(), sort_keys=True).encode()).hexdigest()
        self.entries.append(e)
        return e

    def verify(self) -> bool:
        prev = GENESIS
        for e in self.entries:
            if e.prev != prev:
                return False
            if hashlib.sha256(json.dumps(e.body(), sort_keys=True).encode()).hexdigest() != e.hash:
                return False
            prev = e.hash
        return True
