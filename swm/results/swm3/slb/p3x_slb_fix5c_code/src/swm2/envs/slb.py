"""ServeLearnBench DEVELOPMENT scenarios as a step-level environment for SWM v2 / SWM3 (``SLBDev``).

Upstream: Infini-AI-Lab/ServeLearnBench @ 57aa919 (Apache-2.0), imported, never edited. Needs the ``servelearnbench``
package (VM venv ``~/swm/slb-venv``). The v2 block adapter (``swm2.slb.method.SWMv2Method``) runs the OFFICIAL agent
loop and can therefore only append text to the system prompt; the SWM3 presets (controller, online context, skills,
structural map, experience pipeline) need the step-level loop (``swm2.runtime.loop``). This module puts the official
world, tools, ``finish`` contract, tool budget, timestamps and verifier under that loop.

Hold-out discipline (``archaeology/P2_environments.md`` §4.1, ``archaeology/P3_BRIEF.md``)
------------------------------------------------------------------------------------------
* development: ``banking_l1``, ``banking_l2``, ``retail_l1``; reserved: ``banking_l3``, ``retail_l2``, ``retail_l3``,
  ``pitch_l1..l3``. ``SLBDev`` refuses a reserved or unknown scenario BEFORE anything of it is imported or built
  (upstream builds a scenario lazily, by name, in ``scenarios.get_bundle``).

What crosses to the system (agent-visible only)
-----------------------------------------------
* ``make(ref)`` -> the step env and a ``swm.agent.Task`` with the stamped instruction ("Current timestamp: t" line,
  ``protocol.stamp_serving`` / ``stamp_test``), the domain and the official system prompt. Refs are opaque positions
  (``s0001`` = serving stream position 1, ``w0t003`` = fourth test task of window 0): the upstream ``task_id`` (which
  can encode family / slice / window labels, F1 §8.3) never leaves this module, and neither do ``task.z``,
  ``task.actions``, ``task.answer`` or the rule module.
* ``evaluate`` -> the official verifier's reward as ``Feedback(success = reward >= 1, score = reward,
  text = "Score: n/100.")`` -- the official outcome line, nothing else. ``eval_meta(ref)`` (category, window, phase)
  is for the harness's result rows only and must never be passed to a system.

Official acting protocol, as reproduced under our loop (``servelearnbench/agent.py``, ``protocol.py``)
------------------------------------------------------------------------------------------------------
* tools = the domain tools + the domain's ``finish``; a rejected ``finish`` (schema) is an ordinary tool error;
* 50 domain tool calls per episode (enforced by the upstream ``Env``; ``finish`` exempt), 100 model turns;
* one tool call per turn: requested from the provider (``parallel_tool_calls=false``, as upstream ``llm.py``) and
  enforced: a turn with several ENVIRONMENT calls executes none of them (``MSG_MULTI``);
* a turn without a tool call before ``finish`` gets the corrective message ``MSG_NO_ACTION`` and the episode goes on
  (``SLBExecutorLLM``; at most ``max_nudges`` per episode, then the episode ends unfinished and scores 0);
* after an accepted ``finish`` the episode is over: ``SLBExecutorLLM`` answers the loop's next turn itself with an
  empty final message (no model call).
Differences from the official loop that remain are listed in the docstring of ``experiments/swm3/slb/run.py``.

Read / write
------------
``is_read`` is the world model's name-prefix rule (``get_*``, ``find_*``, ``read_docs`` ...). Everything else is a
write: the state-changing domain tools (banking decisions, retail order operations) AND ``finish``, whose payload
(refusal code / answer) is graded like a state change. So a refusal-only episode has one write (``finish``), and the
experience pipeline's dependency slice ends with the decision call followed by ``finish``.
"""
from __future__ import annotations

import json
from typing import Any

from swm.agent import Task
from swm.llm import ChatResult, Usage
from swm2.wm.features import is_read_action

from .protocol import Feedback

DEV_SCENARIOS = ("banking_l1", "banking_l2", "retail_l1")
RESERVED_SCENARIOS = ("banking_l3", "retail_l2", "retail_l3", "pitch_l1", "pitch_l2", "pitch_l3")
UPSTREAM = "Infini-AI-Lab/ServeLearnBench@57aa919b5ae71d60c38a7ed559262447406f1e8b"
FINISH = "finish"
MSG_FINISHED = "not executed: the episode has already ended with `finish`."
SLB_PROTOCOL: dict[str, Any] = {"max_turns": 100, "max_actions": 0, "execute_final_turn": True,
                                "source": "servelearnbench protocol.py: MAX_STEPS=100, ENGINE_TOOL_BUDGET=50 (in Env)"}


class ReservedScenarioError(PermissionError):
    pass


def check_scenario(scenario: str) -> str:
    if scenario in RESERVED_SCENARIOS or scenario.startswith("pitch"):
        raise ReservedScenarioError(f"{scenario!r} is a reserved (held-out) ServeLearnBench scenario")
    if scenario not in DEV_SCENARIOS:
        raise ReservedScenarioError(f"{scenario!r} is not a development scenario ({', '.join(DEV_SCENARIOS)})")
    return scenario


def slb_is_read(key: str) -> bool:
    return key != FINISH and is_read_action(key)


def slb_action_key(name: str, args: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    return name, dict(args or {})


class SLBEnv:
    """One episode's world under v1's ``ToolEnvironment`` protocol, on top of the upstream ``Env``."""

    def __init__(self, bundle: dict[str, Any], task: Any, *, single_call: bool = True) -> None:
        from servelearnbench import agent  # noqa: PLC0415 -- SLB venv only
        self._agent = agent
        self.inner = agent.new_env(bundle)
        self.inner.reset(task)
        self.domain = bundle["meta"]["domain"]
        self.specs = agent.tool_specs(self.inner.tools_info, self.domain)
        self.single_call = single_call
        self.finished = False
        self.reject = 0          # environment calls of the current turn to refuse (several calls in one turn)
        self.nudges = 0
        self.env_steps = 0       # every upstream Env.step of this episode, whoever asked for it (executor, a skill,
        self._multi_n = 0        # an enforcement probe); refusals answered here without a step are not counted
        self.trace: list[dict[str, Any]] = []  # upstream step-trace shape (kind, name, args, obs)

    def tool_schemas(self) -> list[dict[str, Any]]:
        return json.loads(json.dumps(self.specs))

    def _step(self, kind: str, name: str, args: dict[str, Any], obs: str, **extra: Any) -> None:
        self.trace.append({"kind": kind, "name": name, "args": args, "obs": obs, "raw": "", "reasoning": "", **extra})

    def execute(self, name: str, args: dict[str, Any]) -> tuple[bool, str]:
        from servelearnbench.engine.types import Action  # noqa: PLC0415
        ag = self._agent
        args = dict(args or {})
        if self.finished:
            return False, MSG_FINISHED
        if self.reject > 0:
            self.reject -= 1
            err = ag.MSG_MULTI.format(n=self._multi_n)
            self._step("invalid", "(multi_action)", {"tool": name}, err, invalid_reason="multi_action")
            return False, err
        if name == FINISH:
            fspec = next(t for t in self.specs if t["function"]["name"] == FINISH)
            ferr = ag.finish_args_error(args, fspec)
            if ferr:
                self._step("tool", FINISH, args, ferr, rejected=True)
                return False, ferr
            self.inner.step(Action(name=FINISH, kwargs=args))
            self.env_steps += 1
            self.finished = True
            self._step("finish", FINISH, args, "")
            return True, ag.FINISH_ACK
        if name not in self.inner.tools_map:
            err = ag.MSG_UNKNOWN.format(name=name)
            self._step("invalid", "(unknown_tool)", {"tool": name, "arguments": args}, err,
                       invalid_reason="unknown_tool")
            return False, err
        obs = self.inner.step(Action(name=name, kwargs=args)).observation
        self.env_steps += 1
        self._step("tool", name, args, obs)
        return not str(obs).startswith("Error"), str(obs)

    def turn(self, n_env_calls: int) -> None:
        """Called by ``SLBExecutorLLM`` with the number of environment tool calls of the turn about to execute."""
        self._multi_n = n_env_calls
        self.reject = n_env_calls if (self.single_call and n_env_calls > 1) else 0


class SLBDev:
    """A development scenario: the official serving stream, the per-window test sets and the official verifier."""

    name = "slb"
    obs_limit = 200_000  # upstream does not truncate observations
    protocol = SLB_PROTOCOL

    def __init__(self, scenario: str, *, single_call: bool = True) -> None:
        self.scenario = check_scenario(scenario)  # before any import of the scenario
        from servelearnbench import protocol as P  # noqa: PLC0415 -- SLB venv only
        from servelearnbench.scenarios import get_bundle, n_windows  # noqa: PLC0415
        from servelearnbench.scoring import category  # noqa: PLC0415
        self._P = P
        self.single_call = single_call
        b = self._bundle = get_bundle(scenario, fresh=True)
        self.domain = str(b["meta"]["domain"])
        self.system_prompt = str(b["meta"]["system_prompt"])
        self.n_windows = int(n_windows(b))
        serving = list(b["serving"])
        P.stamp_serving(serving)
        self._tasks: dict[str, Any] = {}
        self._meta: dict[str, dict[str, Any]] = {}
        self._serving: dict[int, list[str]] = {w: [] for w in range(self.n_windows)}
        self._tests: dict[int, list[str]] = {}
        for i, t in enumerate(serving, 1):
            ref, w = f"s{i:04d}", int(t.z["window"])
            self._tasks[ref] = t
            self._serving[w].append(ref)
            self._meta[ref] = {"phase": "serving", "window": w, "timestamp": i,
                               "category": category(self.domain, t.z.get("slice"))}
        for w in range(self.n_windows):
            tests = list(b["test_set"](w))
            ts = P.stamp_test(tests, b["serving"], w)
            self._tests[w] = []
            for k, t in enumerate(tests):
                ref = f"w{w}t{k:03d}"
                self._tasks[ref] = t
                self._tests[w].append(ref)
                self._meta[ref] = {"phase": "test", "window": w, "timestamp": ts,
                                   "category": category(self.domain, (t.z or {}).get("slice"))}
        self.current: SLBEnv | None = None

    # ------------------------------------------------------------------ harness side
    def task_refs(self) -> list[str]:
        return self.serving_refs()

    def serving_refs(self, window: int | None = None) -> list[str]:
        ws = range(self.n_windows) if window is None else [window]
        return [r for w in ws for r in self._serving[w]]

    def test_refs(self, window: int | None = None) -> list[str]:
        ws = range(self.n_windows) if window is None else [window]
        return [r for w in ws for r in self._tests[w]]

    def eval_meta(self, ref: str) -> dict[str, Any]:
        """EVALUATOR-SIDE labels of a ref (phase, window, timestamp, category) for result rows. Never for a system."""
        return dict(self._meta[ref])

    def tool_names(self) -> list[str]:
        return [t.name() for t in self._bundle["tools"]] + [FINISH]

    # ------------------------------------------------------------------ DevEnvironment
    def fresh(self, ref: str) -> tuple[SLBEnv, Task]:
        """A new instance of ``ref`` that is NOT registered as the running episode (skill validation)."""
        if ref not in self._tasks:
            raise KeyError(f"unknown ref {ref!r}")
        t = self._tasks[ref]
        m = self._meta[ref]
        env = SLBEnv(self._bundle, t, single_call=self.single_call)
        task = Task(id=ref, instruction=str(t.instruction), domain=self.domain,
                    meta={"ref": ref, "t": int(m["timestamp"]), "system": self.system_prompt})
        return env, task

    def make(self, ref: str, t: int = 0) -> tuple[SLBEnv, Task]:
        env, task = self.fresh(ref)
        self.current = env
        return env, task

    def evaluate(self, ref: str, env: SLBEnv, episode: Any = None) -> Feedback:
        try:
            reward = float(env.inner.compute_reward().reward)
        except Exception:  # noqa: BLE001 -- a grader crash counts as a failure
            reward = 0.0
        reward = max(0.0, min(1.0, reward))
        return Feedback(reward >= 1.0, round(reward, 4), self._P.score_line(reward))

    def record(self, ref: str, env: SLBEnv, reward: float) -> str:
        """The upstream episode record text (``protocol.episode_record``) of an episode run on ``env``."""
        return self._P.episode_record(str(self._tasks[ref].instruction), env.trace, reward)

    def action_key(self, name: str, args: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        return slb_action_key(name, args)

    @staticmethod
    def is_read(key: str) -> bool:
        return slb_is_read(key)

    def scope(self, task: Task) -> str:
        return f"slb/{task.domain or self.domain}"

    def executor(self, llm: Any, *, max_nudges: int = 3) -> "SLBExecutorLLM":
        return SLBExecutorLLM(llm, self, max_nudges=max_nudges)


class SLBExecutorLLM:
    """The executor model as the loop sees it on SLB: ends the conversation after an accepted ``finish`` without a
    model call, sends the official corrective message after a turn without a tool call, and tells the running
    environment how many environment calls the turn about to execute carries (one-call-per-turn rule)."""

    def __init__(self, llm: Any, dev: SLBDev, *, max_nudges: int = 3) -> None:
        self.llm, self.dev, self.max_nudges = llm, dev, int(max_nudges)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.llm, name)

    def chat(self, messages: list[dict[str, Any]], **kw: Any) -> Any:
        env = self.dev.current
        if env is None or kw.get("purpose", "act") != "act":
            return self.llm.chat(messages, **kw)
        env.reject = 0
        if env.finished:
            return ChatResult("", "", Usage(), {"choices": [{"message": {"content": ""}}]}, [])
        if self.dev.single_call:  # as the official client: one tool call per turn is requested, then enforced
            kw["extra"] = {"parallel_tool_calls": False, **(kw.get("extra") or {})}
        total = Usage()
        while True:
            res = self.llm.chat(messages, **kw)
            total.add(res.usage)
            if res.tool_calls or env.nudges >= self.max_nudges:
                break
            env.nudges += 1
            msg = env._agent.MSG_NO_ACTION  # noqa: SLF001
            env._step("invalid", "(no_action)", {}, "", invalid_reason="no_action")  # noqa: SLF001
            # in place: the loop owns this list; nothing already sent is rewritten
            messages.append({"role": "assistant", "content": res.text or ""})
            messages.append({"role": "user", "content": msg})
        res.usage = total
        offered = {t.get("function", {}).get("name") for t in kw.get("tools") or []}
        plugin = offered - set(self.dev.tool_names())  # recall, skill tools ...: not environment calls
        env.turn(sum(1 for tc in res.tool_calls or [] if tc.get("function", {}).get("name") not in plugin))
        return res


__all__ = ["DEV_SCENARIOS", "RESERVED_SCENARIOS", "UPSTREAM", "SLB_PROTOCOL", "ReservedScenarioError", "SLBDev",
           "SLBEnv", "SLBExecutorLLM", "check_scenario", "slb_action_key", "slb_is_read"]
