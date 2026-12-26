"""``GMLCarcLearner``: the UNCHANGED ensemble learner (``swm2.carc.ensemble.EnsembleCarcLearner``, the protected
baseline) plus a mechanism layer that acts only where the baseline meets a task it has no program for.

Two additions, both after the instance's first examples are bought (where the baseline tries exact transfer):
  1. GROUNDING (sandbox only, no model call): every mechanism schema re-infers its parameters from the new examples
     and is scored on them (``mechanisms.score_pairs``); posterior rank = log score + log prior (the schema's
     verification and transfer record). A schema that reproduces every example becomes an ensemble member
     (``origin = "mechanism:<alias>"``) and is checked like any other member -- mechanism-level transfer.
  2. PRIOR FOR THE PROPOSER: the first message of every new conversation (Haiku waves and the escalated proposer)
     shows the top schemas whose score reaches ``gml_min``, with how much of THESE examples each explains, and
     defines them as callable functions (``<alias>_infer``, ``<alias>_apply``) for the program to compose.
Re-grounded whenever the suite has grown since the last grounding. Frozen tests: the schema store never changes.
Nothing else of the baseline is altered (submission rules, budgets, escalation, the knowledge store).
"""
from __future__ import annotations

import math
from typing import Any

from swm2.carc.ensemble import EnsembleCarcLearner
from swm2.carc.sandbox import run_programs

from .mechanisms import MechanismStore, harness, score_pairs

HEAD = ("MECHANISMS learned from your earlier, DIFFERENT tasks, ranked by how much of THESE examples each explains "
        "once its parameters are re-inferred from them. Each is a hypothesis about the KIND of transformation, not "
        "this task's answer: use one (or combine them, or adapt its idea) only where it fits every example. These "
        "functions are already defined when your program runs:")


class GMLCarcLearner(EnsembleCarcLearner):
    def __init__(self, llm: Any, *, mech_state: dict[str, Any] | None = None, gml_top: int = 3,
                 gml_min: float = 0.5, gml_members: bool = True, gml_prompt: bool = True, **kw: Any) -> None:
        super().__init__(llm, **kw)
        self.mstore = MechanismStore(mech_state)
        self.gml_top, self.gml_min = int(gml_top), float(gml_min)
        self.gml_members, self.gml_prompt = bool(gml_members), bool(gml_prompt)
        for k in ("gml_groundings", "gml_full", "gml_member_ok", "gml_shown", "gml_shown_msgs"):
            self.c[k] = 0

    # ------------------------------------------------------------------ grounding
    def _ground(self, w: Any) -> list[tuple[float, dict[str, Any], dict[str, Any]]]:
        if getattr(w, "gml_n", -1) == len(w.pos):
            return w.gml
        mechs = self.mstore.mechs()
        w.gml_n, w.gml = len(w.pos), []
        if not mechs or not w.pos:
            return w.gml
        self.c["sandbox_runs"] += 1
        self.c["gml_groundings"] += 1
        res = run_programs([harness(m["code"], w.pos) for m in mechs], [p[0] for p in w.pos])
        ranked = []
        for m, outs in zip(mechs, res):
            fit = score_pairs(w.pos, outs)
            post = math.log(max(fit["score"], 1e-3)) + self.mstore.log_prior(m)
            ranked.append((post, m, fit))
        ranked.sort(key=lambda r: -r[0])
        w.gml = ranked
        info = getattr(w, "gml_info", None) or {"groundings": []}
        info["groundings"].append({"n_pos": len(w.pos), "top": [[m["alias"], f["score"], f["exact"], f["full"]]
                                                                for _, m, f in ranked[:5]],
                                   "n_full": sum(1 for _, _, f in ranked if f["full"]),
                                   "n_above": sum(1 for _, _, f in ranked if f["score"] >= self.gml_min)})
        w.gml_info = info
        return ranked

    def _try_transfer(self, w: Any) -> bool:
        hit = super()._try_transfer(w)
        ranked = self._ground(w)
        if not self.gml_members:
            return hit
        added = False
        for _, m, fit in ranked:
            if not fit["full"]:
                continue
            self.c["gml_full"] += 1
            free = next((i for i, s in enumerate(w.slots[:self.k]) if s is None), None)
            if free is None:
                break
            mem = {"program": harness(m["code"], w.pos), "lib": "", "desc": f"mechanism {m['name']}",
                   "origin": f"mechanism:{m['alias']}", "slot": free, "messages": None, "rounds": 0, "shown": set()}
            self._eval(w, [mem])
            if mem.get("ok"):
                w.slots[free] = mem
                w.path.append("mechanism")
                self.c["gml_member_ok"] += 1
                added = True
        return hit or added

    # ------------------------------------------------------------------ prior for the proposer
    def _first_message(self, w: Any, slot: int, old: dict[str, Any] | None) -> tuple[str, set[int]]:
        text, shown = super()._first_message(w, slot, old)
        if not self.gml_prompt or old is not None or not self.mstore.mechs() or len(w.pos) < 1:
            return text, shown
        ranked = [r for r in self._ground(w) if r[2]["score"] >= self.gml_min][:self.gml_top]
        if not ranked:
            return text, shown
        lib = self.mstore.library([m["id"] for _, m, _ in ranked])
        if lib not in (w.lib or ""):
            w.lib = (w.lib + "\n\n" + lib) if w.lib else lib
        self.c["gml_shown_msgs"] += 1
        if not getattr(w, "gml_shown", None):
            w.gml_shown = True
            self.c["gml_shown"] += 1
        info = getattr(w, "gml_info", None) or {"groundings": []}
        info["shown"] = sorted({m["alias"] for _, m, _ in ranked} | set(info.get("shown", [])))
        w.gml_info = info
        sec = HEAD + "\n" + "\n".join(self.mstore.describe(m, f) for _, m, f in ranked)
        return sec + "\n\n" + text, shown

    def _emit(self, w: Any, info: dict[str, Any]) -> None:
        g = getattr(w, "gml_info", None)
        if g is not None:
            info = {**info, "gml": g}
        super()._emit(w, info)


__all__ = ["GMLCarcLearner"]
