"""Progress reporting: every long loop prints done/total, %, elapsed, rate and ETA (flushed, so it
shows up live in nohup logs and Slurm .out files)."""
from __future__ import annotations

import sys
import time


def stage(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] == {msg}", flush=True, file=sys.stdout)


def _fmt(s: float) -> str:
    s = int(s)
    return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


class Progress:
    """Call ``step()`` once per finished item; prints about every ``every_pct`` % or ``every_s`` seconds."""

    def __init__(self, total: int, label: str, every_pct: float = 5.0, every_s: float = 30.0):
        self.total, self.label = max(total, 1), label
        self.done = 0
        self.t0 = self._last = time.time()
        self._next_pct = every_pct
        self.every_pct, self.every_s = every_pct, every_s
        self.notes: dict[str, int] = {}
        stage(f"{label}: {total} items")

    def step(self, n: int = 1, **counters) -> None:
        self.done += n
        for k, v in counters.items():
            self.notes[k] = self.notes.get(k, 0) + v
        pct = 100.0 * self.done / self.total
        now = time.time()
        if pct >= self._next_pct or now - self._last >= self.every_s or self.done == self.total:
            while self._next_pct <= pct:
                self._next_pct += self.every_pct
            self._last = now
            el = now - self.t0
            rate = self.done / el if el > 0 else 0.0
            eta = (self.total - self.done) / rate if rate > 0 else float("inf")
            extra = "".join(f" {k}={v}" for k, v in self.notes.items())
            print(f"[{time.strftime('%H:%M:%S')}]   {self.label}: {self.done}/{self.total} ({pct:5.1f}%) "
                  f"elapsed {_fmt(el)} rate {rate * 60:.1f}/min ETA {_fmt(eta) if rate > 0 else '?'}{extra}",
                  flush=True)
