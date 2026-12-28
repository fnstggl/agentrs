"""Readable discovery traces, written while the learner works: what it predicted, which competing explanations it held, what it chose, what happened, what it believed afterwards.
Nothing here is reconstructed later, and nothing is a story about thoughts: every line is a number the learner computed."""
from __future__ import annotations

import numpy as np
import torch

from . import neural as N
from . import unseen as U
from . import worlds as W
from .core import Ledger, rng_of
from .neural_agent import ARR, NeuralAgent, planned


def say(a, kin):
    """An experiment in words."""
    t = []
    for i, t0, t1, *f in a.get("segs", []):
        t.append(f"push {'body' if kin else 'node'} {i} from step {t0} to {t1} with {np.round(f, 2).tolist()}")
    for k, w in (("remove", "without"), ("block", "with a blocked link"), ("clamp", "holding fixed")):
        if a.get(k):
            t.append(f"{w} {a[k]}")
    return "; ".join(t) or "watch without touching"


class Recorder(NeuralAgent):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.log, self.last = [], None

    def disagreement(self, acts):
        d = super().disagreement(acts)
        self.last = (acts, d)
        return d

    @torch.no_grad()
    def views(self):
        """Competing explanations of everything seen so far: name -> coefficients."""
        K = len(self.runs)
        v = {"nothing acts except what is known before the first run": self.table[0], "one law for all runs": self.table[-1]}
        if K >= 2:
            v["only the newest run counts"] = self._belief([[K - 1]])
            v["all runs but the newest"] = self._belief([list(range(K - 1))])
        return v

    def step(self):
        self.last = None
        a = self.choose()
        if a is None:
            return False
        c = W.canon(self.spec, [a], self.spec["T"])
        if self.lab.start is not None:
            c["y0"][0] = self.lab.start()[:, None]
        views = self.views()
        said = {k: self.m.rollout(t[:1], planned(c, self.spec["T"]), self.spec["T"], self.spec["dt"])[1][..., 0] for k, t in views.items()}
        tr = self.lab.run(a)
        n = self.spec["N"]
        y = np.asarray(tr["y"])[:, :, :n, 0] if np.asarray(tr["y"]).ndim == 4 else np.asarray(tr["y"])[..., :n]
        base = float(((y[1:] - y[:1]) ** 2).mean()) + 1e-9
        e = {k: round(float(((p[: len(y)][1:] - y[1:]) ** 2).mean()) / base, 4) for k, p in said.items()}
        r = {"run": len(self.runs) + 1, "experiment": say(a, self.spec["kind"] == "kin"), "price": round(float(a["price"]), 2), "candidates": len(self.last[0]) if self.last else 1,
             "error_of_each_explanation": e, "size_of_what_happened": round(base ** 0.5, 4)}
        if self.last:
            d = self.last[1]
            i = next(k for k, x in enumerate(self.last[0]) if x is a)
            r["disagreement_chosen_and_median"] = [round(float(d[i]), 3), round(float(np.median(d)), 3)]
            r["per_price_rank"] = int((d / np.array([x["price"] for x in self.last[0]]) > d[i] / a["price"]).sum()) + 1
        old = self.table[-1]
        self.absorb(a, tr)
        if self.m.kind in ("revise", "whole", "library") and hasattr(self.m.fast, "counted"):
            r["weight_of_every_run_afterwards"] = [round(float(v), 2) for v in self.m.fast.counted[0]]
        r["belief_change"] = round(float((self.table[-1] - old).norm() / (self.table[-1].norm() + 1e-9)), 3)
        self.log.append(r)
        return True


def world(tag, key, select="fixed", seed=0):
    """One whole investigation with its record; at the end the learner also asks whether an entity is missing. ``error_on_new_interventions`` comes from the judge and is never seen by the learner."""
    from .neural_eval import ckpt
    torch.set_num_threads(1)
    m, w = N.load(ckpt(tag)["model"]), W.World(*key)
    j = W.Judge(w)
    lab = W.Lab(w, Ledger(), "full", W.BUDGET)
    ag = Recorder(m, lab, rng_of("agent", seed, *w.key), select)
    err = lambda: round(float(j.errors(*ag.predict(ag.freeze(), j.canon, w.T_long), w.regime_at(lab.spent())).mean()), 4)
    e = [err()]
    while ag.step():
        e.append(err())
        ag.log[-1]["error_on_new_interventions"] = e[-1]
    out = {"tag": tag, "key": list(key), "law_shown_to_reader_only": w.family, "entities_seen": w.N, "entities_really": w.N_all, "error_before": e[0], "runs": ag.log}
    if m.kind in ("law", "whole", "library") and len(ag.runs) >= 3:
        ev = {q: torch.stack([torch.tensor(r[q], dtype=torch.float32) for r in ag.runs])[None] for q in ARR}
        if m.kind == "library":
            out["specialist_that_spoke_after_every_run"] = [m.names[int(m.speaks(t)[0])] for t in ag.table]
            m = m.speaker(ev, ag.dt)
        f = U.posit(m, ev, ag.dt)
        out["asked_for_a_missing_entity"] = {"log_error_on_left_out_runs_without_and_with": [round(f["before"], 3), round(f["after"], 3)], "kept": bool(f["kept"]), "start_found": np.round(f["start"].tolist(), 2).tolist()}
        if w.kind == "kin" and w.N_all > w.N:
            out["asked_for_a_missing_entity"]["start_shown_to_reader_only"] = np.round(W.rng_of("dark", *w.key).uniform(-1.2, 1.2, (w.N_all, 2))[[k for k in range(w.N_all) if k not in w.vis]], 2).tolist()
    return out


def text(t):
    L = [f"### World {'/'.join(map(str, t['key'][:3]))} (law, for the reader only: {t['law_shown_to_reader_only']}; {t['entities_seen']} of {t['entities_really']} entities are measured)",
         f"Error on interventions it never saw, before any run: {t['error_before']} (1 = as if nothing acted).", "", "| Run | Experiment (price) | Error of each explanation for this run, before it was made | Weight of all runs afterwards | Error on new interventions |", "|---|---|---|---|---|"]
    for r in t["runs"]:
        L.append(f"| {r['run']} | {r['experiment']} ({r['price']}) | " + "; ".join(f"{k}: {v}" for k, v in r["error_of_each_explanation"].items()) + f" | {r.get('weight_of_every_run_afterwards', '')} | {r['error_on_new_interventions']} |")
    a = t.get("asked_for_a_missing_entity")
    if a:
        L += ["", f"Is an entity missing? Log error on left-out runs without and with one: {a['log_error_on_left_out_runs_without_and_with']}. Kept: {a['kept']}. Start found: {a['start_found']}" + (f", true start: {a['start_shown_to_reader_only']}." if "start_shown_to_reader_only" in a else ".")]
    return "\n".join(L)


def improvement(job):
    """One self-improvement lineage in words, from its record only."""
    from . import records as R
    from .rsi import NAMES
    r = R.load(job)[job]["result"]
    L = [f"### {job}: improver `{r['strategy']}`, ancestor `{r['start']}`", "", "Scores are mean log unexplained shares on fresh worlds, lower is better. `Control` = the parent trained on with the same compute. Only worlds the improver never saw decide about acceptance.", ""]
    for x in r["log"]:
        q, I = x["learner"], x["improver_before"]
        want = np.array(I["table"]) @ np.array(q["symptoms"], float) / np.sqrt(len(q["symptoms"]))
        top = np.argsort(-want)[:3]
        L.append(f"**Round {x['round'] + 1}.** What the improver expects of its best three changes here: " + (", ".join(f"`{NAMES[i]}` {want[i]:+.3f}" for i in top) if np.abs(want).max() > 1e-9 else "nothing, it has no experience yet") + ".")
        L += ["", "| Trial | Steps | Gain over the parent on worlds for selection |", "|---|---|---|"]
        L += [f"| {', '.join(c['edit']) or 'no change'} | {c['steps']} | {c['gain']:+.3f} |" for c in q["children"]]
        ci = q["interval"]
        L += ["", f"Chosen: {', '.join(q['edit']) or 'no change'}. Child {q['child']:.3f}, control {q['control']:.3f}, difference {ci[0]:+.3f} ({ci[1]:+.3f} to {ci[2]:+.3f}) on unseen worlds: **{'accepted' if q['accepted'] else 'rejected'}**.", ""]
        s = x.get("self")
        if s:
            L += [f"Change of the improver itself: {s.get('edit', s.get('op'))}, {'accepted' if s.get('accepted') else 'rejected'}.", ""]
    from .detect import boot
    b = boot(r["difference"], by=r["cluster"])
    L += [f"**End against the untouched ancestor with the same total compute, fresh worlds: {b[0]:+.3f} ({b[1]:+.3f} to {b[2]:+.3f}).** Changed settings: {r.get('changed')}", ""]
    return "\n".join(L)


if __name__ == "__main__":
    import json
    import os
    from . import records as R
    salt = json.load(open(os.path.join(R.ROOT, "FREEZE.json")))["salt"]
    head = "Written by `python -m swm2.discovery.trace` from what the learner actually did. Nothing is added afterwards except the name of the law, which the learner never sees.\n\n"
    keys = [("dev4", "gyro", 1, "trace", 0), ("dev4", "regime", 0, "trace", 0), ("dev4", "power", 2, "trace", 0), ("dev4", "release", 0, "trace", 0), ("confirm", "inertia", 1, salt + "_trace", 0), ("confirm", "gate3", 0, salt + "_trace", 0)]
    out = []
    for k in keys:
        try:
            out.append(text(world("main.calm.s0", k)))
        except Exception as e:                                                               # a world that is not usable is named, not hidden
            out.append(f"### World {'/'.join(map(str, k[:3]))}\nnot usable: {e!r}")
    open(os.path.join(R.ROOT, "DISCOVERY_TRACES.md"), "w").write("# Six investigations, step by step\n\n" + head + "\n\n".join(out) + "\n")
    jobs = sorted(k for k, v in R.load("X.self_improvement.").items() if "result" in v and "log" in v["result"])
    open(os.path.join(R.ROOT, "IMPROVEMENT_TRACES.md"), "w").write("# How each lineage of self-improvement went\n\n" + head.split(" Nothing")[0] + "\n\n" + "\n".join(improvement(j) for j in jobs))
