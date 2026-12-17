"""ServeLearnBench cross-environment transfer (p3x_slbx): shared plumbing.

* ``make_model(run)``: the official SLB acting loop (servelearnbench.agent.run_episode, unchanged) driven by
  claude-haiku-5-5 through the session's guarded client (GuardedChat: hard session cap + group cap p3x_slbx 20 USD,
  model-identity check). ``parallel_tool_calls=false`` of the official client is reproduced with Anthropic's
  ``disable_parallel_tool_use``; the loop's one-call-per-turn enforcement is the official one.
* Development scenarios only (banking_l1, banking_l2, retail_l1). ``bundle()`` refuses anything else BEFORE the
  scenario is built.
* Raw traces (task content) go to /home/user/swm_ext/slbx_runs only; the repository gets counts.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "transfer"))
import common  # noqa: E402  sets SWM_COST_LEDGER + ANTHROPIC_API_KEY; BUDGET

from servelearnbench import agent as SA  # noqa: E402
from servelearnbench import llm as SL  # noqa: E402
from servelearnbench import protocol as SP  # noqa: E402
from swm2.carc.budget import GuardedChat  # noqa: E402
from swm2.llm_anthropic import AnthropicChat  # noqa: E402

DEV = ("banking_l1", "banking_l2", "retail_l1")
RUNS = Path(os.environ.get("SLBX_RUNS", "/home/user/swm_ext/slbx_runs"))
GROUP, GROUP_CAP = "p3x_slbx", 20.00
MODEL = "claude-haiku-5-5"


def bundle(name: str):
    if name not in DEV:
        raise PermissionError(f"{name!r} is not a development scenario")
    from servelearnbench.scenarios import get_bundle
    return get_bundle(name, fresh=True)


class FastBudget(common.SessionBudget):
    """The session's SessionBudget (same root: cap.json, ledger, reservations, lock; same reserve() logic) with an
    exactly equivalent but incremental ``spent``: the ledger is append-only, so only whole lines appended since the
    last read are parsed (a partial last line is read next time, as the original skips it). The original re-parses
    the whole 12 MB session ledger twice per call under the exclusive lock, which serialises every process of the
    session. A ledger that shrinks is re-read from the start."""

    def __init__(self, root) -> None:
        super().__init__(root)
        self._off, self._tot, self._pref, self._mu = 0, 0.0, {}, threading.Lock()

    def spent(self, prefix: str = "") -> float:
        with self._mu:
            size = self.ledger.stat().st_size
            if size < self._off:
                self._off, self._tot, self._pref = 0, 0.0, {}
            if prefix and prefix not in self._pref:      # first use of a prefix: full pass for it
                self._pref[prefix] = (0, 0.0)
            if size > self._off or any(o < size for o, _ in self._pref.values()):
                start = min([self._off] + [o for o, _ in self._pref.values()])
                with self.ledger.open("rb") as f:
                    f.seek(start)
                    chunk = f.read(size - start)
                end = chunk.rfind(b"\n") + 1
                pos = start
                for raw in chunk[:end].split(b"\n")[:-1]:
                    nxt = pos + len(raw) + 1
                    try:
                        r = json.loads(raw)
                        c = float(r.get("cost_usd") or 0.0)
                        rid = str(r.get("run_id", ""))
                    except (ValueError, UnicodeDecodeError, AttributeError):
                        pos = nxt
                        continue
                    if pos >= self._off:
                        self._tot += c
                    for k, (o, t) in list(self._pref.items()):
                        if pos >= o and rid.startswith(k):
                            self._pref[k] = (o, t + c)
                    pos = nxt
                self._off = max(self._off, start + end)
                self._pref = {k: (max(o, start + end), t) for k, (o, t) in self._pref.items()}
            return self._pref[prefix][1] if prefix else self._tot


BUDGET = FastBudget(common.BUDGET.root)


class _OneCallChat(AnthropicChat):
    """Official SLB client requests parallel_tool_calls=false: the Anthropic equivalent."""

    def _create(self, kw, extra):
        if kw.get("tools"):
            kw = dict(kw, tool_choice={"type": "auto", "disable_parallel_tool_use": True})
        return super()._create(kw, extra)


class GuardedModel:
    """``servelearnbench.llm.LLM``-compatible: complete(messages, tools=...) -> content/reasoning/tool_calls/finish."""

    def __init__(self, run: str, max_tokens: int = 8000, purpose: str = "agent", group: str = GROUP,
                 group_cap: float = GROUP_CAP) -> None:
        assert run.startswith(group + "_"), run
        inner = _OneCallChat(MODEL, run_id=run, run_cap_usd=group_cap, timeout_s=600.0)
        inner._fallbacks = False
        self.llm = GuardedChat(inner, BUDGET, log_path=None, group=group, group_cap=group_cap)
        self.max_tokens = max_tokens
        self.purpose = purpose
        self.cost = 0.0
        self._lock = threading.Lock()

    @staticmethod
    def _clean(messages):
        out = []
        for m in messages:
            if m.get("role") == "assistant" and not m.get("tool_calls") and not (m.get("content") or "").strip():
                m = dict(m, content="(no tool call)")
            out.append(m)
        return out

    def complete(self, messages, *, tools=None, **_):
        last = None
        for attempt in range(4):
            try:
                res = self.llm.chat(self._clean(messages), purpose=self.purpose, max_tokens=self.max_tokens,
                                    tools=tools)
                break
            except Exception as e:  # noqa: BLE001
                name = type(e).__name__
                if name in ("BudgetExceeded", "ModelMismatch") or "cap" in str(e).lower():
                    raise
                last = e
                time.sleep(5 * (attempt + 1))
        else:
            raise last
        u = res.usage
        with self._lock:
            self.cost += u.cost_usd
        SL._record_usage(SimpleNamespace(prompt_tokens=u.prompt_tokens, completion_tokens=u.completion_tokens,
                                         prompt_tokens_details=SimpleNamespace(cached_tokens=u.cached_tokens),
                                         completion_tokens_details=None), judge=False)
        msg = res.raw["choices"][0]
        fr = msg.get("finish_reason")
        fr = {"end_turn": "stop", "tool_use": "tool_calls", "max_tokens": "length"}.get(fr, fr)
        calls = [{"id": c["id"], "name": c["function"]["name"], "arguments": c["function"]["arguments"]}
                 for c in res.tool_calls]
        return SimpleNamespace(content=res.text or "", reasoning=None, tool_calls=calls, finish_reason=fr,
                               cost=u.cost_usd)

    def text(self, prompt: str, purpose: str, max_tokens: int = 8000) -> tuple[str, float]:
        """One plain (tool-free) call, for a learner."""
        res = self.llm.chat([{"role": "user", "content": prompt}], purpose=purpose, max_tokens=max_tokens)
        with self._lock:
            self.cost += res.usage.cost_usd
        return res.text, res.usage.cost_usd


def episode(model: GuardedModel, b, task, extra: str = "") -> dict:
    """One scored episode with the official loop; returns a row (agent-visible record + experimenter fields)."""
    c0 = time.time()
    reward, trace, usage, _ = SA.run_episode(model, b, task, extra_system=extra)
    z = task.z or {}
    return {"task_id": task.task_id, "window": z.get("window"), "slice": z.get("slice"), "family": z.get("family"),
            "kind": z.get("kind"), "reward": reward.reward, "tokens": usage, "secs": round(time.time() - c0, 1),
            "n_steps": len(trace), "n_tool": sum(1 for s in trace if s.get("kind") == "tool"),
            "invalid": sum(1 for s in trace if s.get("kind") == "invalid"),
            "finished": any(s.get("kind") == "finish" for s in trace),
            "instruction": task.instruction, "record": SP.episode_record(task.instruction, trace, reward.reward),
            "_trace": trace}
