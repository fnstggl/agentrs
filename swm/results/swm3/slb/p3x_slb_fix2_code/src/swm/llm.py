"""Thin OpenAI-compatible chat client with an append-only cost ledger and hard spend caps.

Every LLM call made by this research track goes through :class:`LLMClient` so that

* tokens (prompt / cached prompt / completion / reasoning) and list-price cost are recorded per call to
  ``results/cost_ledger.jsonl`` together with a ``purpose`` tag (``act``, ``learn``, ``consolidate``,
  ``skill_synth``, ``exam``, ...) and a ``run_id`` -- so learning cost and inference cost are separable;
* a provider-level cap (see ``BUDGET.md``) is enforced before each call by summing the ledger;
* responses can be cached on disk (keyed by model + messages + params) for deterministic replays of
  analysis code. Caching is OFF for experiment runs unless explicitly enabled, because a cached
  response would under-report cost.

Only the standard library is used so the module can be imported inside any benchmark's virtualenv.
"""
from __future__ import annotations

import dataclasses
import datetime as _dt
import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

SWM_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LEDGER = Path(os.environ.get("SWM_COST_LEDGER", SWM_ROOT / "results" / "cost_ledger.jsonl"))

# Hard caps in USD per provider for the whole research track (mirror of BUDGET.md).
PROVIDER_CAPS = {"deepseek": 95.00, "openrouter": 6.00}  # user approved 20 -> 26 -> 31 (account held 28.95); Phase II top-up: +$30 on the 27.35 spent (user, 23:42 UTC; LEDGER 23:42); round 3: +$30 more (user, 12-10 ~04:20 UTC; mostly for new SWM variants, baselines run once and reused); 12-13: user raised 87.35 -> 95.00 (in chat: "raise the total cap to like $95 total", prioritise discovery)

PROVIDERS = {
    "deepseek": {"base_url": "https://api.deepseek.com", "key_env": "DEEPSEEK_API_KEY"},
    "openrouter": {"base_url": "https://openrouter.ai/api/v1", "key_env": "OPENROUTER_API_KEY"},
}


@dataclasses.dataclass(frozen=True)
class Price:
    """USD per 1M tokens. ``in_hit`` is the cached-prompt price."""

    in_miss: float
    in_hit: float
    out: float


# List prices checked 2026-12-09 (DeepSeek docs pricing page; OpenRouter /api/v1/models).
# DeepSeek has peak/off-peak pricing: peak = 01:00-04:00 and 06:00-10:00 UTC Mon-Fri; off-peak is half.
_DEEPSEEK_PEAK = {
    "deepseek-flash": Price(0.30, 0.006, 1.20),
    "deepseek-v4-pro": Price(1.32, 0.044, 3.96),
}
_OPENROUTER = {
    "z-ai/glm-5.3-flash": Price(0.042, 0.042, 0.184),
    "qwen/qwen3.8-27b": Price(0.06, 0.06, 1.96),
    "anthropic/claude-haiku-5.5": Price(0.10, 0.01, 0.50),
    "openai/gpt-oss-20b": Price(0.03, 0.03, 0.13),
    "qwen/qwen3.7-flash": Price(0.03, 0.03, 0.13),
}

# Short aliases used in configs and reports.
MODEL_ALIASES = {
    "ds-flash": ("deepseek", "deepseek-flash"),
    "ds-pro": ("deepseek", "deepseek-v4-pro"),
    "glm-flash": ("openrouter", "z-ai/glm-5.3-flash"),
    "qwen27b": ("openrouter", "qwen/qwen3.8-27b"),
    "haiku": ("openrouter", "anthropic/claude-haiku-5.5"),
    "gpt-oss-20b": ("openrouter", "openai/gpt-oss-20b"),
}


def _deepseek_is_peak(now: _dt.datetime | None = None) -> bool:
    now = now or _dt.datetime.now(_dt.timezone.utc)
    if now.weekday() >= 5:
        return False
    h = now.hour
    return 1 <= h < 4 or 6 <= h < 10


def price_for(provider: str, model: str, when: _dt.datetime | None = None) -> Price:
    if provider == "deepseek":
        p = _DEEPSEEK_PEAK[model]
        if _deepseek_is_peak(when):
            return p
        return Price(p.in_miss / 2, p.in_hit / 2, p.out / 2)
    if model in _OPENROUTER:
        return _OPENROUTER[model]
    raise KeyError(f"no price for {provider}/{model}; add it to swm/llm.py before use")


class BudgetExceeded(RuntimeError):
    pass


@dataclasses.dataclass
class Usage:
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float = 0.0
    calls: int = 0
    latency_s: float = 0.0

    def add(self, other: "Usage") -> None:
        for f in dataclasses.fields(self):
            setattr(self, f.name, getattr(self, f.name) + getattr(other, f.name))

    def as_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class ChatResult:
    text: str
    reasoning: str
    usage: Usage
    raw: dict[str, Any]
    tool_calls: list[dict[str, Any]] = dataclasses.field(default_factory=list)


_ledger_lock = threading.Lock()


def ledger_spend(provider: str | None = None, ledger: Path = DEFAULT_LEDGER, run_id: str | None = None) -> float:
    if not ledger.exists():
        return 0.0
    total = 0.0
    with ledger.open() as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if provider and r.get("provider") != provider:
                continue
            if run_id and r.get("run_id") != run_id:
                continue
            total += float(r.get("cost_usd", 0.0))
    return total


class LLMClient:
    """OpenAI-compatible chat client bound to one model.

    ``model`` is an alias from MODEL_ALIASES or ``provider:model``.
    ``run_cap_usd`` optionally caps spend for this client's run_id (checked before every call).
    """

    def __init__(
        self,
        model: str,
        *,
        run_id: str = "adhoc",
        ledger: Path = DEFAULT_LEDGER,
        run_cap_usd: float | None = None,
        thinking: bool | None = None,
        effort: str | None = None,
        cache_dir: Path | None = None,
        timeout_s: float = 300.0,
        max_retries: int = 5,
    ) -> None:
        if model in MODEL_ALIASES:
            self.provider, self.model = MODEL_ALIASES[model]
        elif ":" in model:
            self.provider, self.model = model.split(":", 1)
        else:
            raise ValueError(f"unknown model alias {model!r}")
        self.alias = model
        conf = PROVIDERS[self.provider]
        self.base_url = conf["base_url"].rstrip("/")
        self.api_key = os.environ.get(conf["key_env"], "")
        if not self.api_key:
            raise RuntimeError(f"{conf['key_env']} not set")
        self.run_id = run_id
        self.ledger = Path(ledger)
        self.run_cap_usd = run_cap_usd
        self.thinking = thinking
        self.effort = effort
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.total = Usage()
        self._spent_run = ledger_spend(run_id=run_id, ledger=self.ledger) if run_cap_usd else 0.0

    def no_thinking_extra(self) -> dict[str, Any]:
        """Body fields that switch reasoning off for ONE call (``chat(extra=...)``); {} where there is none.
        DeepSeek (api-docs.deepseek.com/guides/thinking_mode, read 2026-12-13): ``thinking.type`` enabled |
        disabled, ``reasoning_effort`` low | high | max, no reasoning-token budget parameter; ``max_tokens``
        counts reasoning and reply together (maximum 384K)."""
        if self.provider == "deepseek":
            return {"thinking": {"type": "disabled"}}
        if self.provider == "openrouter":
            return {"reasoning": {"enabled": False}}
        return {}

    # ------------------------------------------------------------------ budget
    def _check_budget(self) -> None:
        cap = PROVIDER_CAPS.get(self.provider)
        if cap is not None:
            spent = ledger_spend(self.provider, self.ledger)
            if spent >= cap:
                raise BudgetExceeded(f"{self.provider} cap ${cap:.2f} reached (spent ${spent:.4f})")
        if self.run_cap_usd is not None and self._spent_run >= self.run_cap_usd:
            raise BudgetExceeded(f"run {self.run_id} cap ${self.run_cap_usd:.2f} reached (${self._spent_run:.4f})")

    # ------------------------------------------------------------------ call
    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        purpose: str,
        max_tokens: int = 4096,
        temperature: float | None = None,
        json_mode: bool = False,
        tools: list[dict[str, Any]] | None = None,
        extra: dict[str, Any] | None = None,
        meta: dict[str, Any] | None = None,
    ) -> ChatResult:
        body: dict[str, Any] = {"model": self.model, "messages": messages, "max_tokens": max_tokens}
        if temperature is not None:
            body["temperature"] = temperature
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        if tools:
            body["tools"] = tools
        if self.provider == "deepseek":
            if self.thinking is not None:
                body["thinking"] = {"type": "enabled" if self.thinking else "disabled"}
            if self.effort:
                body["reasoning_effort"] = self.effort
        elif self.provider == "openrouter":
            if self.thinking is False:
                body["reasoning"] = {"enabled": False}
            elif self.effort:
                body["reasoning"] = {"effort": self.effort}
            body["usage"] = {"include": True}
        if extra:
            body.update(extra)
            if (body.get("thinking") or {}).get("type") == "disabled":
                body.pop("reasoning_effort", None)  # a per-call "no thinking" override carries no effort

        cache_path = None
        if self.cache_dir:
            key = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
            cache_path = self.cache_dir / f"{key}.json"
            if cache_path.exists():
                data = json.loads(cache_path.read_text())
                res = self._parse(data, 0.0)
                res.usage = Usage()  # cached: no new spend
                return res

        self._check_budget()
        data, latency = self._post(body)
        res = self._parse(data, latency)
        self._record(res, purpose, meta,
                     request_sha256=hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest())
        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(data))
        return res

    def _post(self, body: dict[str, Any]) -> tuple[dict[str, Any], float]:
        url = f"{self.base_url}/chat/completions"
        payload = json.dumps(body).encode()
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            req = urllib.request.Request(
                url,
                data=payload,
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                method="POST",
            )
            t0 = time.time()
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    data = json.loads(resp.read().decode())
                if "error" in data and "choices" not in data:
                    raise RuntimeError(f"API error: {str(data['error'])[:500]}")
                return data, time.time() - t0
            except urllib.error.HTTPError as e:  # retry on 429/5xx only
                msg = e.read().decode(errors="replace")[:500]
                last_err = RuntimeError(f"HTTP {e.code}: {msg}")
                if e.code not in (408, 429, 500, 502, 503, 504):
                    raise last_err from e
            except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as e:
                last_err = e
            time.sleep(min(60, 2 ** attempt + 1))
        raise RuntimeError(f"LLM call failed after {self.max_retries} attempts: {last_err}")

    def _parse(self, data: dict[str, Any], latency: float) -> ChatResult:
        choice = data["choices"][0]
        msg = choice.get("message", {})
        u = data.get("usage", {}) or {}
        prompt = int(u.get("prompt_tokens", 0))
        cached = int(u.get("prompt_cache_hit_tokens", (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)) or 0)
        completion = int(u.get("completion_tokens", 0))
        reasoning = int((u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0)
        if self.provider == "openrouter" and u.get("cost") is not None:
            cost = float(u["cost"])  # OpenRouter reports actual billed cost
        else:
            p = price_for(self.provider, self.model)
            cost = ((prompt - cached) * p.in_miss + cached * p.in_hit + completion * p.out) / 1e6
        usage = Usage(prompt, cached, completion, reasoning, cost, 1, latency)
        return ChatResult(
            text=msg.get("content") or "",
            reasoning=msg.get("reasoning_content") or msg.get("reasoning") or "",
            usage=usage,
            raw=data,
            tool_calls=msg.get("tool_calls") or [],
        )

    @staticmethod
    def response_sha256(res: "ChatResult") -> str:
        """Digest of what the model returned (text + tool calls), stored in the ledger so that any record citing a
        call (e.g. skill provenance) can be checked against the response actually received. Added Phase II."""
        blob = res.text + "\x00" + json.dumps(res.tool_calls or [], sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    def _record(self, res: ChatResult, purpose: str, meta: dict[str, Any] | None,
                request_sha256: str | None = None) -> None:
        self.total.add(res.usage)
        if self.run_cap_usd is not None:
            self._spent_run += res.usage.cost_usd
        rec = {
            "ts": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "run_id": self.run_id,
            "provider": self.provider,
            "model": self.model,
            "purpose": purpose,
            **res.usage.as_dict(),
            "response_sha256": self.response_sha256(res),
        }
        if request_sha256:
            rec["request_sha256"] = request_sha256
        if meta:
            rec["meta"] = meta
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        with _ledger_lock, self.ledger.open("a") as f:
            f.write(json.dumps(rec) + "\n")


def extract_json(text: str) -> Any:
    """Parse the first JSON object/array in ``text`` (tolerates ```json fences and prose)."""
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else t
        if t.rstrip().endswith("```"):
            t = t.rstrip()[:-3]
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        pass
    starts = [i for i in (t.find("{"), t.find("[")) if i >= 0]
    if not starts:
        raise ValueError(f"no JSON in: {text[:200]}")
    start = min(starts)
    opener = t[start]
    closer = "}" if opener == "{" else "]"
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(t)):
        c = t[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c == opener:
            depth += 1
        elif c == closer:
            depth -= 1
            if depth == 0:
                return json.loads(t[start : i + 1])
    raise ValueError(f"unterminated JSON in: {text[:200]}")
