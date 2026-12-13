"""experiments/swm3/arch/replay.py --trace RUN.json --name NAME [--arch SWITCHES] [--block N] [--limit K] [--dry]

OFFLINE learner evaluation: a recorded run of the benchmark (the trace file the runner wrote: every request, action
and observation) is replayed through the REAL adapter code path (swm2.clb.system: change detection, evidence,
surprise, scheduling, learner sessions), with the executor replaced by a stand-in that returns the recorded actions.
No executor call is made and the benchmark is not needed; only the learner is called (``--dry``: not even that --
the learner is replaced by a no-op, which shows WHEN sessions would run and what they would cost in material).

What comes out (results/swm3/arch/replay_<NAME>.json, counts only):
  * learner: sessions, sessions that wrote nothing, calls, tokens, cost, material characters; wall-clock;
  * stores: entries / tokens at the end and per instance;
  * coverage of what later instances needed: for every instance t > 1, the identifiers in its recorded error-free
    actions that an EARLIER observation or request had shown (so a memory could hold them) and that its own request
    does not give away; the share of those present in the memory rendered at the start of t;
  * rediscovery: later instances whose recorded actions asked again for something an earlier observation had shown
    and the replayed memory holds (a memory the agent ignored) vs does not hold (a memory that was missing it);
  * contradicted: identifiers the memory at the start of t names and that an observation of t reports as not
    existing (structural error);
  * for wrong recorded results: how many actions preceded them and whether the memory at that point held a
    DISPUTED / unconfirmed / note entry (support switch) -- what the calibrated-use rule would have had to act on.
The recorded executor did not act on the replayed memory, so this measures the LEARNER (what it stores, when, at
what price), not the end-to-end reward; the online check (check.sh) does that.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import re
import time
from pathlib import Path
from typing import Any

import pydantic

from swm.llm import ChatResult, Usage
from swm2.clb import system as S
from swm2.clb.stores import looks_like_error, structural_error, verdict

IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")


class Base:
    def record_usage_event(self, e: Any) -> None:
        pass


@dataclasses.dataclass
class Resp:
    action: Any
    metadata: dict | None = None


class Ev:
    def __init__(self, **kw: Any) -> None:
        self.__dict__.update(kw)


@dataclasses.dataclass
class Q:
    prompt: str
    instance_id: str
    response_schema: type
    metadata: dict | None = None


@dataclasses.dataclass
class Obs:
    content: str
    instance_complete: bool = True
    metadata: dict | None = None


class Recorded:
    """The executor stand-in: returns the recorded action of the current step."""
    provider, model, retries, refusals = "replay", "recorded", 0, 0

    def __init__(self) -> None:
        self.next: dict[str, Any] = {}
        self.total = Usage()

    def chat(self, messages: list[dict], **kw: Any) -> ChatResult:
        return ChatResult(json.dumps({"plan": "", "uses": [], **self.next}), "", Usage(0, 0, 0, 0, 0.0, 1, 0.0), {})


class NoLearner:
    provider, model, retries, refusals = "replay", "none", 0, 0

    def __init__(self) -> None:
        self.total = Usage()

    def chat(self, messages: list[dict], **kw: Any) -> ChatResult:
        return ChatResult("dry run", "", Usage(sum(len(str(m.get("content", ""))) for m in messages) // 4, 0, 0, 0, 0.0, 1, 0.0),
                          {"choices": [{"message": {"content": "dry run"}}]})


def schema_for(action: dict[str, Any]) -> type:
    return pydantic.create_model("Act", **{k: (Any, None) for k in action})


def idents(text: str) -> set[str]:
    return {m.lower() for m in IDENT.findall(text)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--arch", default="")
    ap.add_argument("--block", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--model", default="ds-flash")
    ap.add_argument("--cap", type=float, default=0.25)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    trace = json.load(open(a.trace))
    inter = trace["interactions"]
    order: list[str] = []
    by: dict[str, list[dict]] = {}
    for it in inter:
        iid = it["query"]["instance_id"]
        if iid not in by:
            order.append(iid)
        by.setdefault(iid, []).append(it)
    if a.limit:
        order = order[: a.limit]
    reward = {o["instance_id"]: o["reward"] for o in trace.get("instance_outcomes") or []}

    out_dir = Path(__file__).resolve().parents[3] / "results" / "swm3" / "arch"
    Cls = S.make_system_class(Base, Resp, Ev, baseline=False)
    sysm = Cls(model=a.model, run_id=f"arch_replay_{a.name}", cap_usd=a.cap, block=a.block, thinking="off",
               learner_thinking="on", code_skills="off", arch=a.arch, max_tokens=8000,
               root=str(Path.home() / "swm" / "runs" / "arch" / f"replay_{a.name}"))
    rec = Recorded()
    sysm.llm = rec
    if a.dry:
        sysm.learner_llm = NoLearner()

    seen_before: set[str] = set()      # identifiers shown by observations / requests of earlier instances
    rows = []
    for n, iid in enumerate(order):
        steps = by[iid]
        memory = sysm.stores.render()
        mem_ids = idents(memory)
        req = steps[0]["query"]["prompt"] or ""
        acts_ok, contradicted, obs_all = set(), set(), ""
        for k, it in enumerate(steps):
            act = it["response"]["action"]
            act = act if isinstance(act, dict) else {"action": act}
            rec.next = act
            sysm.respond(Q(it["query"]["prompt"] or "", iid, schema_for(act)))
            ob = it["observation"]
            content = str(ob.get("content") or "")
            last = k == len(steps) - 1
            nxt = None
            if last and n + 1 < len(order):
                nq = by[order[n + 1]][0]["query"]
                nxt = Q(nq["prompt"] or "", order[n + 1], schema_for({}))
            if not last:
                obs_all += "\n" + content
                if structural_error(content):
                    contradicted |= {x for x in idents(content) if x in mem_ids} & idents(json.dumps(act))
                elif not looks_like_error(content):
                    acts_ok |= idents(json.dumps(act))
            sysm.observe(Obs(content, instance_complete=last), nxt)
        final = str(steps[-1]["observation"].get("content") or "")
        needed = (acts_ok & seen_before) - idents(req)
        v = verdict(final)
        rows.append({"t": n + 1, "actions": len(steps), "verdict": v, "reward": reward.get(iid),
                     "needed": len(needed), "covered": len(needed & mem_ids),
                     "missing_in_memory": len(needed - mem_ids), "contradicted": len(contradicted),
                     "memory_tokens": len(memory) // 4,
                     "flags_in_memory": {k: memory.count(k) for k in ("DISPUTED", "unconfirmed", "STALE")},
                     "entries": dict(sysm.stores.counts()["entries"])})
        seen_before |= idents(obs_all) | idents(req)

    L = sysm.learn_log
    use = [u for s in L for u in s["usage_attempts"]]
    need, cov = sum(r["needed"] for r in rows), sum(r["covered"] for r in rows)
    wrong = [r for r in rows if r["verdict"] is False]
    summary = {
        "name": a.name, "trace": str(Path(a.trace).parent.name), "arch": a.arch, "block": a.block, "dry": a.dry,
        "instances": len(rows), "wall_s": round(time.time() - t0, 1),
        "learner": {"sessions": len(L), "sessions_without_write": sum(1 for s in L if not s.get("ops")),
                    "calls": sum(u["calls"] for u in use), "prompt_tokens": sum(u["prompt_tokens"] for u in use),
                    "completion_tokens": sum(u["completion_tokens"] for u in use),
                    "cost_usd": round(sum(u["cost_usd"] for u in use), 5),
                    "material_chars": sum(s["material_chars"] for s in L),
                    "requests_per_session": [s.get("n_requests", len(s["t"])) for s in L],
                    "why": {w: sum(1 for s in L for x in s.get("why", []) if x == w)
                            for w in sorted({x for s in L for x in s.get("why", [])})}},
        "stores_end": sysm.stores.counts(),
        "coverage": {"needed": need, "covered": cov, "share": round(cov / need, 3) if need else None,
                     "second_half_share": (lambda h: round(sum(r["covered"] for r in h) / max(1, sum(r["needed"] for r in h)), 3))(rows[len(rows) // 2:])},
        "contradicted_identifiers": sum(r["contradicted"] for r in rows),
        "wrong_results": {"n": len(wrong), "after_1_or_2_actions": sum(1 for r in wrong if r["actions"] <= 3),
                          "with_flagged_memory": sum(1 for r in wrong if r["flags_in_memory"]["DISPUTED"] or r["flags_in_memory"]["unconfirmed"])},
        "per_instance": rows,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"replay_{a.name}.json").write_text(json.dumps(summary, indent=1))
    p = summary
    print(f"replay {a.name} (arch='{a.arch}', block={a.block}{', dry' if a.dry else ''}): {len(rows)} instances in {p['wall_s']} s | "
          f"learner sessions {p['learner']['sessions']} ({p['learner']['sessions_without_write']} wrote nothing), "
          f"{p['learner']['prompt_tokens']} in / {p['learner']['completion_tokens']} out tokens, ${p['learner']['cost_usd']} | "
          f"coverage {cov}/{need} = {p['coverage']['share']} (2nd half {p['coverage']['second_half_share']}) | "
          f"contradicted {p['contradicted_identifiers']} | end stores {p['stores_end']['entries']} | why {p['learner']['why']}")


if __name__ == "__main__":
    main()
