"""Claim 4: what can a learner see? Empirical inventory of every evaluator->learner call (method, payload keys, value
types, every string value) on one full C1-style cell per task (learning schedule + evaluation of all policies), with
REHAB-A's kNN retrieval agent behind a recording handle. Reviewer code.

Checks: (a) family label constant ("task") everywhere; (b) payload keys only from the public API; (c) regime / family /
sealed information in strings (episode ids, run ids); (d) decodability of the hidden regime from public scalars
(episode counter in the id, time stamps) on recurring; (e) evaluation outcomes delivered only inside evaluation
episodes and never while learning is on.
usage: python leak_audit.py -> results/cam_rehab/VERIFY-C/leak_audit.json
"""
from __future__ import annotations

import collections
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402

from vc_common import OUT_ROOT, atomic_json  # noqa: E402

from rehab_c.agents_c import make_agent_c  # noqa: E402
from rehab_c.tasks import eval_regimes, learning_schedule, make_evaluator  # noqa: E402

PUBLIC = {"begin_run": {"run_id", "family"}, "begin_episode": {"episode_id", "family", "goal", "obs", "time"},
          "decide": {"cands", "time"}, "result": {"obs", "time"}, "end_episode": {"episode_id", "steps"},
          "verified": {"episode_id", "t", "r_obj", "success", "progress", "new"},
          "set_mode": {"learning", "explore", "policy"}, "diagnostics": set(), "end_run": set(), "resources": set()}


class Rec:
    def __init__(self, agent):
        self.a = agent
        self.log = []
        self.learning = True

    def call(self, method, payload=None):
        keys, strings = set(), []

        def walk(o, path):
            if isinstance(o, dict):
                for k, v in o.items():
                    if path == "":
                        keys.add(k)
                    walk(v, f"{path}.{k}")
            elif isinstance(o, (list, tuple)):
                for i, v in enumerate(o[:50]):
                    if isinstance(v, dict):
                        keys.update(v.keys())
                    walk(v, f"{path}[]")
            elif isinstance(o, str):
                strings.append((path, o))
        walk(payload, "")
        if method == "set_mode":
            self.learning = bool(payload.get("learning", True))
        self.log.append({"m": method, "keys": sorted(keys), "strings": strings, "learning": self.learning,
                         "n": len(payload) if isinstance(payload, list) else None,
                         "verified_eps": sorted({e["episode_id"] for e in payload}) if method == "verified" else None,
                         "time": payload.get("time") if isinstance(payload, dict) else None})
        return getattr(self.a, method)(payload)


def audit(task: str, seed: int = 107):
    fam = seed - 60
    ev = make_evaluator(task, 9_900_000 + seed, family_offset=fam)
    h = Rec(make_agent_c("retrieval", seed=seed))
    h.call("begin_run", {"run_id": "run0", "family": ev.labels[0]})
    n_ep, block = (80, 20) if task == "labworld" else (120, 30)
    sched = learning_schedule(task, n_ep, block)
    ep_regime = {}
    for r in sched:
        ev.set_regime(r)
        c0 = ev.ep_counter
        ev.run_block(h, 0, block, stream="train")
        for c in range(c0 + 1, ev.ep_counter + 1):
            ep_regime[c] = r
    regs = eval_regimes(task)
    for pol in ("ordinary", "learned", "param_init"):
        for r in regs:
            ev.heldout_eval(h, 0, max(2, 48 // len(regs)), key="eval", policy=pol, regime=r)
    L = h.log
    extra = collections.defaultdict(set)
    for e in L:
        for k in set(e["keys"]) - PUBLIC.get(e["m"], set()):
            extra[e["m"]].add(k)
    fams = sorted({s for e in L for p, s in e["strings"] if p.endswith(".family")})
    ep_ids = [s for e in L for p, s in e["strings"] if p.endswith(".episode_id") and e["m"] == "begin_episode"]
    eval_ids = [i for i in ep_ids if i.startswith("eval")]
    train_ids = [i for i in ep_ids if not i.startswith("eval")]
    regime_marker_eval = sorted({m.group(0) for i in eval_ids for m in [re.search(r"-r\d", i)] if m})
    # decodability of the hidden regime during learning from the episode counter in the id
    dec = None
    if len(set(ep_regime.values())) > 1:
        ok = 0
        for i in train_ids:
            c = int(i.rsplit("-", 1)[1])
            ok += int(((c - 1) // block) % 2 == ep_regime.get(c, -1))
        dec = {"rule": "regime = ((counter - 1) // block) % 2", "correct": ok, "n": len(train_ids)}
    # evaluation outcomes: delivered while learning is off only for eval episode ids
    ver_eval_in_learning = sum(1 for e in L if e["m"] == "verified" and e["learning"]
                               and any(x.startswith("eval") for x in e["verified_eps"]))
    ver_train_in_eval = sum(1 for e in L if e["m"] == "verified" and not e["learning"]
                            and any(not x.startswith("eval") for x in e["verified_eps"]))
    return {"task": task, "n_calls": len(L), "methods": dict(collections.Counter(e["m"] for e in L)),
            "non_public_keys": {k: sorted(v) for k, v in extra.items()}, "family_values": fams,
            "run_ids": sorted({s for e in L for p, s in e["strings"] if p.endswith(".run_id")}),
            "train_id_examples": train_ids[:3], "eval_id_examples": eval_ids[:2] + eval_ids[-2:],
            "regime_markers_in_eval_ids": regime_marker_eval, "regime_decodable_from_train_id": dec,
            "eval_outcomes_delivered_while_learning": ver_eval_in_learning,
            "train_outcomes_delivered_during_eval": ver_train_in_eval,
            "other_strings": sorted({(p, s) for e in L for p, s in e["strings"]
                                     if not p.endswith((".family", ".episode_id", ".run_id", ".policy"))})[:20]}


if __name__ == "__main__":
    out = {"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "tasks": {}}
    for t in ("markov", "recurring", "delayed", "silent_rare", "labworld"):
        try:
            out["tasks"][t] = audit(t)
        except Exception as e:  # noqa: BLE001
            out["tasks"][t] = {"error": repr(e)[:500]}
        print(t, {k: v for k, v in out["tasks"][t].items() if k not in ("other_strings",)}, flush=True)
    atomic_json(os.path.join(OUT_ROOT, "leak_audit.json"), out)
