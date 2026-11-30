"""OpenAI-compatible chat client (Groq) with a content-addressed disk cache.

Every request is hashed (model, messages, tools, sampling params). The first response is stored
with its usage, headers that matter for rate limits, and wall time; later identical requests are
served from disk. Experiments are therefore resumable and re-analysis never re-bills. Provider-side
nondeterminism at temperature 0 is real; caching freezes one sample and the report says so.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import threading
import time
from pathlib import Path

import httpx

from .paths import CACHE, ROOT


def _load_dotenv(path: Path = ROOT / ".env") -> None:
    """Minimal .env reader (KEY=VALUE lines); never overrides variables already set in the shell."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            if v.strip() and k.strip() not in os.environ:
                os.environ[k.strip()] = v.strip()


_load_dotenv()

GROQ_ROOT = "https://api.groq.com/openai/v1"
# Any OpenAI-compatible server (e.g. a local vLLM server): TOOLTRUST_BASE_URL=http://127.0.0.1:PORT/v1
BASE_ROOT = os.environ.get("TOOLTRUST_BASE_URL", GROQ_ROOT).rstrip("/")

# Paid route for models whose free-tier daily token cap (~200k/day) would take days: OpenRouter, pinned to
# Groq with fallbacks disabled, so every response comes from the same serving stack as the free-tier calls
# already cached. The pin is sent in the request body but kept OUT of the cache key, so cached results stay valid.
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODELS = set(filter(None, os.environ.get(
    "TOOLTRUST_OPENROUTER_MODELS", "openai/gpt-oss-20b,openai/gpt-oss-120b").split(",")))
OPENROUTER_PIN = {"provider": {"order": ["Groq"], "allow_fallbacks": False}, "usage": {"include": True}}
# Models served only through OpenRouter, under a distinct local name so their cache and results never mix with
# another serving stack. qwen3.8-27b: the GPU cluster's storage quota had no room for the weights (239/250 GB) and
# OpenRouter has no Groq route for it, so the whole run comes from one pinned provider. Thinking is disabled to
# match how Groq served it (0/448 Groq responses carried reasoning; median 49 output tokens).
OPENROUTER_ROUTES = {
    "qwen/qwen3.8-27b@deepinfra": {"model": "qwen/qwen3.8-27b", "provider": "DeepInfra", "quantization": "fp8",
                                   "extra": {"reasoning": {"enabled": False}}, "price": (0.15, 1.875)},
}
# Groq list prices on OpenRouter, USD per million tokens (2026-11-30), used only if a response lacks usage.cost.
OPENROUTER_PRICE = {"openai/gpt-oss-20b": (0.075, 0.30), "openai/gpt-oss-120b": (0.15, 0.60)}
SPEND_FILE = CACHE / "openrouter_spend.jsonl"


def is_upstream_tool_failure(message: str) -> bool:
    """Groq's tool_use_failed, as OpenRouter relays it. Seen wordings: "Tool call validation failed: ..." and
    "Failed to parse tool call arguments as JSON". Both are a malformed tool call by the model."""
    m = message.lower()
    return m.startswith("upstream error from ") and "tool call" in m


class DailyLimitReached(RuntimeError):
    """The provider's per-day request or token quota is exhausted; resume later from cache."""


class BudgetExhausted(DailyLimitReached):
    """Spending on the paid route reached TOOLTRUST_MAX_USD. Raises like a daily cap so runs stop cleanly."""


class SpendGuard:
    """Cross-process spend ledger (one JSON line per paid call), checked under a file lock before each call."""

    def __init__(self, path: Path = SPEND_FILE, max_usd: float | None = None):
        self.path = path
        self.max_usd = float(max_usd if max_usd is not None else os.environ.get("TOOLTRUST_MAX_USD", "1.40"))

    def total(self) -> float:
        if not self.path.exists():
            return 0.0
        return sum(json.loads(l)["usd"] for l in self.path.read_text().splitlines() if l.strip())

    def check(self, reserve_usd: float) -> None:
        import fcntl
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path.with_suffix(".lock"), "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            spent = self.total()
        if spent + reserve_usd > self.max_usd:
            raise BudgetExhausted(f"OpenRouter spend ${spent:.4f} + next call would exceed ${self.max_usd:.2f}")

    def record(self, model: str, usd: float, key: str) -> float:
        import fcntl
        with open(self.path.with_suffix(".lock"), "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            with open(self.path, "a") as f:
                f.write(json.dumps({"t": time.time(), "model": model, "usd": usd, "request_key": key}) + "\n")
            return self.total()


def _parse_duration(s: str | None) -> float:
    """Groq reset headers look like '1m26.4s', '3.51s', '512ms', '2h1m'."""
    if not s:
        return 0.0
    total = 0.0
    for num, unit in re.findall(r"([\d.]+)(ms|h|m|s)", s):
        total += float(num) * {"ms": 0.001, "s": 1, "m": 60, "h": 3600}[unit]
    return total


class TokenWindow:
    """Client-side sliding 60 s token budget, so requests are paced *before* the provider rejects them.

    On Groq every request counts toward the daily request cap, including ones rejected with 429 for
    the per-minute token limit; retrying after rejections cost ~1.5 extra requests per success. The
    estimate is deliberately pessimistic (prompt chars / 3 + an output allowance) and is corrected
    with the real usage once the response arrives.
    """

    def __init__(self, tokens_per_min: int):
        self.budget = tokens_per_min
        self.events: list[list[float]] = []   # [timestamp, tokens]
        self.lock = threading.Lock()

    def acquire(self, est: int) -> list[float]:
        while True:
            with self.lock:
                now = time.time()
                self.events = [e for e in self.events if now - e[0] < 60.0]
                used = sum(e[1] for e in self.events)
                if used + est <= self.budget or not self.events:
                    ev = [now, float(est)]
                    self.events.append(ev)
                    return ev
                wait = 60.0 - (now - self.events[0][0]) + 0.05
            time.sleep(max(wait, 0.05))

    def settle(self, ev: list[float], actual: int | None):
        if actual:
            with self.lock:
                ev[1] = float(actual)


# Free-tier per-minute caps observed in Groq's 429 messages (2026-11-30), kept ~10% under.
GROQ_TPM = {"qwen/qwen3.8-27b": 6300, "openai/gpt-oss-20b": 7200, "openai/gpt-oss-120b": 7200}


class LLMClient:
    def __init__(self, api_key: str | None = None, root: str = BASE_ROOT, cache_dir: Path = CACHE,
                 timeout: float = 600.0, max_wait_s: float = 900.0):
        self._windows: dict[str, TokenWindow] = {}
        self._capped: dict[str, str] = {}   # model -> provider message, once its daily cap is hit
        self._paced = root == GROQ_ROOT
        self.api_key = api_key or os.environ.get("TOOLTRUST_API_KEY") or os.environ.get("GROQ_API_KEY")
        self.root = root
        self.base_url = f"{root}/chat/completions"
        self.cache_dir = Path(cache_dir)
        self.http = httpx.Client(timeout=timeout)
        self.max_wait_s = max_wait_s  # a 429 asking to wait longer than this is treated as a daily cap
        self._lock = threading.Lock()
        self.calls = 0
        self.cache_hits = 0

    @staticmethod
    def request_key(payload: dict) -> str:
        return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    def _path(self, model: str, key: str) -> Path:
        return self.cache_dir / re.sub(r"[^A-Za-z0-9_.-]", "_", model) / key[:2] / f"{key}.json"

    def cached(self, payload: dict) -> dict | None:
        p = self._path(payload["model"], self.request_key(payload))
        return json.loads(p.read_text()) if p.exists() else None

    def build_payload(self, model: str, messages: list, tools: list | None = None, temperature: float = 0.0,
                      max_output_tokens: int | None = None, tool_choice: str | None = None,
                      extra: dict | None = None) -> dict:
        payload = {"model": model, "messages": messages, "temperature": temperature}
        if tools:
            payload["tools"] = tools
            if tool_choice:
                payload["tool_choice"] = tool_choice
        if max_output_tokens:
            payload["max_completion_tokens"] = max_output_tokens
        if extra:
            payload.update(extra)
        return payload

    def complete(self, model: str, prompt: str, temperature: float, max_tokens: int, offline: bool = False) -> dict:
        """Raw-prompt completion (OpenAI ``/completions``), used for the authors' Qwen-FC prompting."""
        payload = {"model": model, "prompt": prompt, "temperature": temperature, "max_tokens": max_tokens,
                   "_endpoint": "completions"}
        return self._send(payload, f"{self.root}/completions", offline)

    def chat(self, model: str, messages: list, tools: list | None = None, temperature: float = 0.0,
             max_output_tokens: int | None = None, tool_choice: str | None = None, extra: dict | None = None,
             offline: bool = False) -> dict:
        payload = self.build_payload(model, messages, tools, temperature, max_output_tokens, tool_choice, extra)
        return self._send(payload, self.base_url, offline)

    def _send(self, payload: dict, url: str, offline: bool) -> dict:
        model = payload["model"]
        key = self.request_key(payload)
        path = self._path(model, key)
        if path.exists():
            self.cache_hits += 1
            return json.loads(path.read_text())
        if offline:
            raise KeyError(f"not cached: {key}")
        if model in self._capped:  # don't spend more (counted) requests once the daily cap is known
            raise DailyLimitReached(self._capped[model])
        body_json = {k: v for k, v in payload.items() if not k.startswith("_")}  # "_" keys only shape the cache key
        api_key = self.api_key
        route = OPENROUTER_ROUTES.get(model)
        via_openrouter = route is not None or (url == f"{GROQ_ROOT}/chat/completions" and model in OPENROUTER_MODELS
                                               and bool(os.environ.get("OPENROUTER_API_KEY")))
        provider = route["provider"] if route else "Groq"
        guard = None
        if via_openrouter:
            if not os.environ.get("OPENROUTER_API_KEY"):
                raise RuntimeError(f"{model} needs OPENROUTER_API_KEY")
            url, api_key = OPENROUTER_URL, os.environ["OPENROUTER_API_KEY"]
            if route:
                pinp = {"order": [provider], "allow_fallbacks": False}
                if route.get("quantization"):
                    pinp["quantizations"] = [route["quantization"]]
                body_json = {**body_json, "model": route["model"], "provider": pinp, "usage": {"include": True},
                             **route.get("extra", {})}
            else:
                body_json = {**body_json, **OPENROUTER_PIN}
            guard = SpendGuard()
            pin, pout = route["price"] if route else OPENROUTER_PRICE.get(model, (0.2, 0.8))
            guard.check((len(json.dumps(body_json)) / 3 * pin + 2000 * pout) / 1e6)  # pessimistic reservation
        if not api_key:
            raise RuntimeError("no API key: set GROQ_API_KEY, or TOOLTRUST_API_KEY for another server")
        ev = win = None
        if self._paced and not via_openrouter:
            win = self._windows.setdefault(model, TokenWindow(GROQ_TPM.get(model, 7000)))
            ev = win.acquire(len(json.dumps(body_json)) // 3 + 600)

        attempts = 0
        while True:
            attempts += 1
            t0 = time.time()
            try:
                r = self.http.post(url, json=body_json, headers={"Authorization": f"Bearer {api_key}"})
            except httpx.TransportError as e:  # transient network/TLS failure: retry, never record as a model output
                if attempts > 8:
                    raise RuntimeError(f"{model}: network error after {attempts} attempts: {e!r}")
                time.sleep(2.0 * attempts + random.random())
                continue
            wall = time.time() - t0
            h = r.headers
            if r.status_code == 402 and "in_flight_budget" in r.text:
                # OpenRouter reserves each in-flight request's maximum possible cost against the balance; this
                # clears as requests finish (the response says to retry after them). Not a spend: wait and retry.
                if attempts > 20:
                    raise RuntimeError(f"{model}: OpenRouter in-flight budget still exhausted after {attempts} tries")
                time.sleep(float(r.headers.get("retry-after") or 30) + random.random() * 5)
                continue
            if r.status_code == 429 or r.status_code >= 500:
                wait = float(h.get("retry-after") or 0) or max(
                    _parse_duration(h.get("x-ratelimit-reset-tokens")), 2.0 * attempts)
                body = r.text[:800]
                if r.status_code == 429 and (wait > self.max_wait_s or "per day" in body.lower()):
                    self._capped[model] = f"{model}: {body}"
                    print(f"[{time.strftime('%H:%M:%S')}] LIMIT {model}: {body}", flush=True)  # full provider message
                    raise DailyLimitReached(f"{model}: {body}")
                # A per-minute limit always clears, so it is retried without an attempt cap; only
                # server errors (5xx) give up. Jitter keeps concurrent workers from retrying in lockstep.
                if r.status_code >= 500 and attempts > 8:
                    raise RuntimeError(f"{model}: giving up after {attempts} attempts: {r.status_code} {body}")
                time.sleep(min(wait, self.max_wait_s) + 0.5 + random.random() * 2.0)
                continue
            if r.status_code != 200:
                # A 400 from tool-call parsing ("tool_use_failed") is a model output, not an infra error:
                # record it as such so it is scored as "no valid call", the same as BFCL's decode failure.
                try:
                    err = r.json().get("error", {})
                except Exception:
                    err = {"message": r.text[:500]}
                # Same event via OpenRouter: Groq's rejection is wrapped as "Upstream error from Groq: Tool call
                # validation failed ...". Scored identically (no valid call), so both routes are comparable.
                upstream_tool_fail = r.status_code == 400 and via_openrouter and is_upstream_tool_failure(
                    str(err.get("message", "")))
                if r.status_code == 400 and (err.get("code") == "tool_use_failed" or upstream_tool_fail):
                    data = {"choices": [{"message": {"role": "assistant", "content": err.get("failed_generation"),
                                                     "tool_calls": None}, "finish_reason": "tool_use_failed"}],
                            "usage": {}}
                else:
                    raise RuntimeError(f"{model}: HTTP {r.status_code}: {r.text[:500]}")
            else:
                data = r.json()
            break

        if win is not None:
            win.settle(ev, (data.get("usage") or {}).get("total_tokens"))
        spent = None
        if via_openrouter:
            if data.get("provider") not in (None, provider):
                raise RuntimeError(f"OpenRouter served {model} from {data.get('provider')!r}, not {provider}; not caching")
            u = data.get("usage") or {}
            usd = u.get("cost")
            if usd is None:
                usd = (u.get("prompt_tokens", 0) * pin + u.get("completion_tokens", 0) * pout) / 1e6
            spent = guard.record(model, float(usd), key)
        choice = data["choices"][0]
        # /completions returns text; store it in the same shape as a chat message
        message = choice["message"] if "message" in choice else {"role": "assistant", "content": choice.get("text")}
        record = {
            "request_key": key,
            "model": model,
            "payload": payload,
            "message": message,
            "finish_reason": choice.get("finish_reason"),
            "usage": data.get("usage", {}),
            "served_model": data.get("model"),
            "system_fingerprint": data.get("system_fingerprint"),
            "wall_s": round(wall, 3),
            "attempts": attempts,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "ratelimit": {k: h.get(k) for k in ("x-ratelimit-remaining-requests", "x-ratelimit-remaining-tokens")},
            "route": f"openrouter->{provider}" if via_openrouter else url,
            "served_provider": data.get("provider"),
            "openrouter_total_usd": spent,
        }
        with self._lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(record, ensure_ascii=False))
            tmp.replace(path)
            self.calls += 1
        return record


def decode_tool_calls(record: dict, name_map: dict[str, str]) -> list[dict]:
    """Model message -> BFCL-style decoded calls ``[{original_name: args_dict}]``.

    Mirrors BFCL's OpenAI FC handler (``json.loads`` of each tool call's arguments). Unknown names
    are kept as-is so the checker scores them as wrong-function. Unparseable arguments become a
    non-dict sentinel, which the checker scores as an incorrect call.
    """
    calls = []
    for tc in (record["message"].get("tool_calls") or []):
        fn = tc.get("function", {})
        name = name_map.get(fn.get("name"), fn.get("name"))
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except json.JSONDecodeError:
            args = "<unparseable>"
        calls.append({name: args})
    return calls
