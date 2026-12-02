"""cam_live.ms_agent — the agent's side of the multiscale strategic level (``predict.ms``; docs/MULTISCALE.md).

* build: heads registered before any checkpoint load; provider ``ms`` registered with the continual learner (LCL must
  be enabled: the strategic level is a level of LCL's decision cycle, not a separate controller).
* ``begin_objective``: no strategy yet; the strategy digest line is removed.
* ``step`` (in ``propose``, before LCL's intention): lightweight monitoring - the repertoire is refreshed (one
  structural candidate per tool family), every strategy is valued (network x authority + evidence model), the
  commitment decision is made (start / continue / adapt / investigate / switch), deliberation (backbone generation of
  new candidates) runs when its value of computation is positive; the current strategy goes into the proposer's
  digest and conditions LCL (``goal``, ``focus``).
* ``decision_diag`` / ``on_decision`` (in LCL's ``select``): the strategic record of the decision (passive journal)
  and the pending forecasts of its strategic consequence.
* ``after_learn``: matured strategic forecasts feed the authority test; per-decision ``ms`` steps.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from .predict.lcl import read_trajectory
from .predict.ms import (MSConfig, MSLoss, MSState, Strategy, attach_ms_heads, commitment, credited,
                         deliberation_voc, evidence_estimate, focus_dist, mix, parse_generated, progress_target,
                         record_ms, score_strategies, strategic_rows, strategy_goal, structural_strategies)

GEN_SYSTEM = ("You are helping an autonomous agent reconsider its overall approach. Answer only with the requested "
              "lines.")
GEN_USER = ("Objective: {objective}\n\nTools the agent has: {tools}\n\nStrategies it has considered so far, with its "
            "own estimated value (0-1) and how long it pursued each in this objective:\n{known}\n\nIts most recent "
            "actions and their results:\n{recent}\n\nPropose up to {k} distinct overall strategies (approaches) for "
            "the objective that differ from the ones above. One line each, exactly:\nSTRATEGY: <one sentence> | "
            "TOOLS: <comma-separated tool names it would use> | P: <your probability 0-1 that it achieves the "
            "objective>")


class MSController:
    def __init__(self, agent: Any, cfg: Any):
        self.a = agent
        self.c = MSConfig.from_cfg(cfg)
        self.heads = attach_ms_heads(agent.model, self.c, int(cfg.seed))
        self.state = MSState(self.c, int(cfg.seed))
        self.provider = MSLoss(self.heads, self.c, self._trajectories, self._current_oid, seed=int(cfg.seed))
        self.cur: Dict[str, Any] = {}           # this decision's strategic record (until ``on_decision``)
        self.n_obj = 0                          # decisions in the current objective
        self.updates = 0

    # ------------------------------------------------------------------------------------------------ data
    def _trajectories(self) -> List[Tuple[str, List[Any]]]:
        lcl = getattr(self.a, "lcl", None)
        return lcl._trajectories() if lcl is not None else []

    def _current_oid(self) -> str:
        t = self.a.task
        return getattr(t, "objective_id", "") if t is not None else ""

    def strategy(self) -> Optional[Strategy]:
        return self.state.by_sid(self.state.current)

    def conditioned(self) -> bool:
        return bool(self.c.condition_values and self.c.learn)

    def goal(self) -> str:
        """The goal LCL's values and intentions are evaluated for: the objective under the current strategy."""
        base = self.a._goal_text()
        s = self.strategy()
        if s is None or not self.conditioned():
            return base
        return strategy_goal(base, s.text)

    def goal_for_record(self, rec: Any, rng: Any) -> str:
        """LCL's training goal of a stored decision: under its recorded strategy for a share ``condition_share`` (the
        random draw is taken only when conditioning applies, so LCL's sampling is otherwise unchanged)."""
        m = record_ms(rec)
        if m is None or not self.conditioned() or rng.random() >= self.c.condition_share:
            return rec.goal_text
        return strategy_goal(rec.goal_text, m["text"])

    def affinity(self, evals: Sequence[Any]) -> List[bool]:
        s = self.strategy()
        if s is None or not s.ops:
            return [False] * len(evals)
        from .predict.ms import affine
        return [affine(e.action.operation, s.ops) for e in evals]

    def focus_actions(self, p: torch.Tensor, actions: Sequence[Any]) -> torch.Tensor:
        """The same focus over actions (the offer's pool ranking: which candidates are offered at all)."""
        s = self.strategy()
        if s is None or not s.ops:
            return p
        from .predict.ms import affine
        return focus_dist(p, [affine(a.operation, s.ops) for a in actions], self.c.focus_share)

    def focus(self, p: torch.Tensor, evals: Sequence[Any]) -> torch.Tensor:
        """Every LCL distribution acts through the current strategy (``predict.ms.focus_dist``)."""
        return focus_dist(p, self.affinity(evals), self.c.focus_share)

    # ------------------------------------------------------------------------------------------------ objective
    def begin_objective(self, task: Any) -> None:
        st = self.state
        if st.current is not None:
            st.log.append({"end_objective": st.objective, "strategy": st.current, "decisions": self.n_obj -
                           st.seg_start})
        st.current, st.seg_start = None, 0
        st.objective = getattr(task, "objective_id", "")
        self.n_obj = 0
        self.cur = {}
        self.a.set_digest_block("strategy", None)

    def _evidence(self) -> Tuple[Dict[str, Dict[str, int]], List[Any]]:
        """Per strategy text, its evidence in the current objective: longest pursuit without a verified positive
        outcome (k_max), the current pursuit (k_cur: the last segment), positives, decisions after the first one;
        and whether the latest credited, matured decision of each failed verifiably."""
        lcl = getattr(self.a, "lcl", None)
        pairs = lcl._current_steps() if lcl is not None else []
        recs = [r for r, _ in pairs]
        steps = [s for _, s in pairs]
        ev: Dict[str, Dict[str, int]] = {}
        segs = strategic_rows(recs, steps)
        prev_text: Optional[str] = None
        for t, seg in enumerate(segs):
            if seg is None:
                prev_text = None
                continue
            e = ev.setdefault(seg.text, {"k_max": 0, "k_cur": 0, "pos": 0, "k_after": 0, "pos_after": 0,
                                         "last_failed": 0, "n": 0})
            if seg.text != prev_text:
                e["k_cur"] = 0                          # a new pursuit of the strategy begins here
            prev_text = seg.text
            s = steps[t]
            e["n"] += 1
            op = recs[t].decision.chosen.operation
            if not credited(op, seg.ops) or s.new is None:
                continue                                # not a test of the strategy / not matured: no evidence
            if s.new or s.r_obj > 0:
                if e["pos"] > 0:                        # the rate after the first positive counts positives too
                    e["k_after"] += 1
                    e["pos_after"] += 1
                e["pos"] += 1
                e["last_failed"] = 0
            else:
                if e["pos"] > 0:
                    e["k_after"] += 1
                else:
                    e["k_cur"] += 1
                    e["k_max"] = max(e["k_max"], e["k_cur"])
                e["last_failed"] = 1 if s.has_verifiable else 0
        return ev, pairs

    # ------------------------------------------------------------------------------------------------ step
    def _remaining(self) -> int:
        t = self.a.task
        lim = getattr(getattr(t, "limits", None), "max_decisions", None) if t is not None else None
        if lim is None or not math.isfinite(float(lim)) or float(lim) <= 0:
            return 8 * int(self.c.delay_max)
        return max(0, int(lim) - self.n_obj)

    def _refresh(self, tools: Sequence[Any]) -> None:
        if not self.c.structural:
            return
        for s in structural_strategies(tools):
            if self.state.add(s):
                self.state.counts["structural_added"] = self.state.counts.get("structural_added", 0) + 1

    def restore_decision(self, decision: Any) -> bool:
        """A decision replayed from the runtime's journal after a restore (``select`` is not run again): the objective's
        decision count, the strategy and its segment, and its pending forecasts are rebuilt from its record."""
        sel = (decision.diagnostics or {}).get("selection")
        m = sel.get("ms") if isinstance(sel, dict) else None
        if not isinstance(m, dict):
            return False
        st = self.state
        sid = m.get("sid")
        if sid is not None and st.by_sid(sid) is not None:
            if sid != st.current:
                st.current, st.seg_start = sid, self.n_obj - int(m.get("commit_len") or 0)
        r = next((x for x in m.get("values") or [] if x.get("sid") == sid), None)
        if r is not None and r.get("f_net") is not None and r.get("f_ev") is not None and \
                decision.decision_id not in st.pending:
            st.pending[decision.decision_id] = {"sid": sid, "f_net": r["f_net"], "f_ev": r["f_ev"],
                                                "objective": st.objective}
        self.n_obj += 1
        return True

    def eligible(self, tools: Sequence[Any]) -> List[Strategy]:
        """The strategies CAM can pursue now: those with an available tool (a strategy without declared operations
        always)."""
        from .predict.ms import affine
        avail = [t.name for t in tools if getattr(t, "available", True)]
        return [s for s in self.state.repertoire if not s.ops or any(affine(n, s.ops) for n in avail)]

    def _value_rows(self, items: Sequence[Any], ev: Dict[str, Dict[str, int]], R: int,
                    reps: Sequence[Strategy]) -> Tuple[List[Dict[str, Any]], float]:
        st, c = self.state, self.c
        reps = list(reps)
        lam = st.level() if (c.learn or c.authority_fixed >= 0) else 0.0
        net = None
        if reps and (c.learn or c.authority_fixed >= 0):
            with self.a._live():
                net = score_strategies(self.a.model, self.heads, items, self.a._goal_text(), [s.text for s in reps])
        rows: List[Dict[str, Any]] = []
        p0s = []
        for s in reps:
            p0 = c.p0 if s.p0 is None else (1 - c.p0_shrink) * c.p0 + c.p0_shrink * float(s.p0)
            p0s.append(p0)
        fresh0 = []
        for s, p0 in zip(reps, p0s):                   # pass 1: every strategy started afresh, no fallback
            e = ev.get(s.text, {})
            fresh0.append(evidence_estimate(e.get("k_max", 0), 0, 0, 0, p0, c, R, 0.0)["v"])
        for i, (s, p0) in enumerate(zip(reps, p0s)):
            e = ev.get(s.text, {})
            others = [v for j, v in enumerate(fresh0) if j != i]
            fb = max(0.0, max(others) - c.switch_cost) if others else 0.0
            is_cur = s.sid == st.current
            est = evidence_estimate(e.get("k_max", 0), e.get("k_cur", 0) if is_cur else 0,
                                    e.get("pos", 0), e.get("k_after", 0), p0, c, R, fb, e.get("pos_after", 0))
            row = {"sid": s.sid, "text": s.text, "source": s.source, "v_ev": est["v"], "sd_ev": est["sd"],
                   "p_eff": est["p_eff"], "f_ev": est["f"], "rem": est["rem"], "k_max": e.get("k_max", 0),
                   "k_cur": e.get("k_cur", 0) if is_cur else 0, "pos": e.get("pos", 0), "p0": p0,
                   "tie": st.rng.random()}
            if net is not None:
                q = net["q"][i].float().cpu()
                row.update(q_net=float(q.mean()), sd_net=float(q.std()) if q.numel() > 1 else 0.0,
                           f_net=float(net["p"][i]))
                v, sd = mix(lam, row["q_net"], row["sd_net"], est["v"], est["sd"])
            else:
                row.update(q_net=None, sd_net=0.0, f_net=None)
                v, sd = est["v"], est["sd"]
            row.update(v=v, sd=sd)
            rows.append(row)
        return rows, lam

    def _generator_ready(self) -> bool:
        bb = getattr(self.a.model, "backbone", None)
        return bool(self.c.generate and getattr(self.a.settings, "use_backbone", False) and bb is not None
                    and getattr(bb, "pretrained", False) and hasattr(bb, "chat_prompt"))

    def _generate(self, tools: Sequence[Any], rows: Sequence[Dict[str, Any]], pairs: Sequence[Any]) -> List[Strategy]:
        """Deliberation: the backbone proposes new candidate strategies (text, tools, its own rating)."""
        bb = self.a.model.backbone
        names = [t.name for t in tools if getattr(t, "available", True)]
        known = "\n".join(f"- {r['text'][:200]} (value {r['v']:.2f}; pursued {r['k_cur'] or r['k_max']} decisions)"
                          for r in rows) or "- none yet"
        recent = []
        for rec, s in list(pairs)[-6:]:
            res = rec.result
            st_ = getattr(getattr(res, "status", None), "value", getattr(res, "status", ""))
            txt = " ".join(o.text for o in (getattr(res, "observations", None) or [])[:1])[:160]
            recent.append(f"- {rec.decision.chosen.operation}: {st_} {txt}")
        user = GEN_USER.format(objective=self.a._goal_text()[:1500], tools=", ".join(names)[:2500], known=known,
                               recent="\n".join(recent) or "- none yet", k=int(self.c.gen_k))
        prompt = bb.chat_prompt(user, system=GEN_SYSTEM, thinking=False)
        with self.a._live():
            out = self.a.model.generate([prompt], max_new_tokens=int(self.c.gen_tokens), temperature=0.7,
                                        seed=self.state.rng.randrange(1 << 30))
        text = out[0][0] if out and out[0] else ""
        res = []
        for body, ops, rating in parse_generated(text, names, int(self.c.gen_k)):
            sid = f"gen:{self.state.n_gen}:{len(res)}"
            res.append(Strategy(sid, body, ops, "generated", rating))
        return res

    def _novel(self, new: Sequence[Strategy]) -> List[Strategy]:
        """The generated strategies that are not restatements of known ones (or of each other): cosine similarity of
        their semantic goal encodings below ``dup_cos``."""
        if not new:
            return []
        known = [s.text for s in self.state.repertoire]
        texts = known + [s.text for s in new]
        with torch.no_grad():
            e = torch.nn.functional.normalize(self.a.model.encode_goals(texts).float(), dim=-1)
        keep: List[Strategy] = []
        kept_idx = list(range(len(known)))
        for j, s in enumerate(new):
            i = len(known) + j
            sim = float((e[kept_idx] @ e[i]).max()) if kept_idx else 0.0
            if sim < float(self.c.dup_cos):
                keep.append(s)
                kept_idx.append(i)
            else:
                self.state.counts["restatements"] = self.state.counts.get("restatements", 0) + 1
        return keep

    def step(self, items: Sequence[Any], tools: Sequence[Any]) -> Dict[str, Any]:
        """Lightweight strategic monitoring and the commitment decision for the coming decision."""
        st, c = self.state, self.c
        self._refresh(tools)
        ev, pairs = self._evidence()
        R = self._remaining()
        rows, lam = self._value_rows(items, ev, R, self.eligible(tools))
        rec: Dict[str, Any] = {"authority": round(lam, 4), "remaining": R}
        # deliberation (deeper strategic reasoning) only when its value of computation is positive
        if self._generator_ready() and rows:
            vb = max(r["v"] for r in rows)
            voc = deliberation_voc(vb, sum(r["v"] for r in rows) / len(rows), st.gen_values, st.n_gen, st.n_novel, c)
            rec["voc"] = round(voc, 4)
            if voc > 0:
                try:
                    new = self._novel(self._generate(tools, rows, pairs))
                    st.n_gen += 1
                    added = [s for s in new if st.add(s)]
                    st.n_novel += 1 if added else 0
                    rec["deliberated"] = {"proposed": [s.text for s in new], "added": [s.sid for s in added]}
                    st.counts["deliberations"] = st.counts.get("deliberations", 0) + 1
                    if added:
                        rows, lam = self._value_rows(items, ev, R, self.eligible(tools))
                        for r in rows:
                            if r["sid"] in {s.sid for s in added}:
                                st.gen_values.append(float(r["v"]))
                except Exception as e:  # noqa: BLE001 — recorded; the decision proceeds with the known strategies
                    st.counts["deliberation_errors"] = st.counts.get("deliberation_errors", 0) + 1
                    rec["deliberation_error"] = f"{type(e).__name__}: {e}"[:300]
        cur = st.current if st.by_sid(st.current) is not None else None
        gone = cur is not None and all(r["sid"] != cur for r in rows)
        if gone:                                  # its tools are no longer available: it cannot be pursued
            cur = None
        cs = st.by_sid(cur)
        last_failed = bool(cs is not None and ev.get(cs.text, {}).get("last_failed"))
        w_R = min(1.0, R / max(1.0, float(c.delay_max)))
        d = commitment(rows, cur, c, lam, w_R, last_failed)
        kind, sid = d["kind"], d["sid"]
        prev = cur
        if gone:
            prev = st.current
            kind = "switch" if sid is not None else "none"
            rec["unavailable"] = prev
        if kind == "none":
            st.current = None
        if kind in ("start", "switch", "investigate") and sid is not None:
            if prev is not None:
                pr = next((r for r in rows if r["sid"] == prev), {})
                rec["terminated"] = {"sid": prev, "decisions": self.n_obj - st.seg_start,
                                     "v": round(float(pr.get("v", 0.0)), 4),
                                     "p_eff": round(float(pr.get("p_eff", 0.0)), 4), "replaced_by": sid}
            st.current, st.seg_start = sid, self.n_obj
            self._interrupt_tactic("strategy " + kind)
        elif kind == "adapt":
            self._interrupt_tactic("adapt")
        st.counts[kind] = st.counts.get(kind, 0) + 1
        s = self.strategy()
        rec.update(kind=kind, sid=s.sid if s else None, text=s.text if s else None, ops=list(s.ops) if s else [],
                   source=s.source if s else None, commit_len=self.n_obj - st.seg_start,
                   alts=[r["text"] for r in rows if s is None or r["sid"] != s.sid],
                   values=[{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()
                            if k not in ("text", "tie")} for r in rows])
        self.cur = rec
        if c.digest:
            self.a.set_digest_block("strategy", self._digest(rows), int(c.digest_chars))
        return rec

    def _interrupt_tactic(self, why: str) -> None:
        lcl = getattr(self.a, "lcl", None)
        if lcl is None or lcl.state.intention is None:
            return
        it = lcl.state.intention
        steps = lcl._current_steps()
        prog = sum(s.r_obj for _, s in steps[int(it.get("start", 0)):])
        x = lcl.state.end_intention(prog)
        lcl.state.counts["intentions_interrupted"] = lcl.state.counts.get("intentions_interrupted", 0) + 1
        lcl.state.log.append({"intention_end": it.get("u"), "progress": prog, "interrupted": why, "x": x})

    def _digest(self, rows: Sequence[Dict[str, Any]]) -> str:
        s = self.strategy()
        if s is None:
            return ""
        r = next((x for x in rows if x["sid"] == s.sid), None)
        k = self.n_obj - self.state.seg_start
        alts = sorted((x for x in rows if x["sid"] != s.sid), key=lambda x: -x["v"])[:2]
        alt = "; ".join(f"{x['text'][:90]} ({x['v']:.2f})" for x in alts)
        val = f"estimated value {r['v']:.2f} +- {r['sd']:.2f}" if r else ""
        return (f"CAM's current strategy, chosen by its strategic values: {s.text} (pursued for {k} decisions; {val}; "
                f"strategic authority {self.state.level():.2f})" + (f"\nalternatives it considered: {alt}" if alt
                                                                     else ""))

    # ------------------------------------------------------------------------------------------------ decision
    def decision_diag(self) -> Optional[Dict[str, Any]]:
        return dict(self.cur) if self.cur.get("text") else (dict(self.cur) if self.cur else None)

    def on_decision(self, decision_id: str) -> None:
        """The decision exists: its strategic forecasts wait for their label (the authority test)."""
        rec = self.cur
        self.n_obj += 1
        if rec.get("sid") is None:
            return
        r = next((x for x in rec.get("values", []) if x.get("sid") == rec["sid"]), None)
        if r is not None and r.get("f_net") is not None and r.get("f_ev") is not None:
            self.state.pending[decision_id] = {"sid": rec["sid"], "f_net": r["f_net"], "f_ev": r["f_ev"],
                                               "objective": self.state.objective}

    # ------------------------------------------------------------------------------------------------ learn
    #: forecasts awaiting labels (a strategy abandoned early never labels its forecasts: they expire)
    MAX_PENDING = 2048

    def after_learn(self, budget_s: float) -> List[Any]:
        st = self.state
        if st.pending:
            lcl = getattr(self.a, "lcl", None)
            oids = list(dict.fromkeys((lcl.objectives if lcl is not None else [])[-3:]))
            cur = self._current_oid()
            for oid in oids:
                try:
                    recs = [r for r in self.a.store.trajectory(oid) if r.decision is not None and r.result is not None]
                except Exception:  # noqa: BLE001
                    continue
                steps = read_trajectory(recs)
                segs = strategic_rows(recs, steps)
                for rec_, seg in zip(recs, segs):
                    did = rec_.decision.decision_id
                    if seg is None or did not in st.pending:
                        continue
                    y = progress_target(recs, steps, seg, self.c, oid != cur)
                    if y is not None:
                        st.forecast_matured(did, y)
            if len(st.pending) > self.MAX_PENDING:
                for k in list(st.pending)[:-self.MAX_PENDING]:
                    st.pending.pop(k, None)
        if not (self.c.learn and self.a.settings.learning) or self.c.steps_per_decision <= 0:
            return []
        ups = self.a.learner.run_providers([self.provider.name], self.c.steps_per_decision, budget_s=budget_s,
                                           trigger="ms per-decision")
        self.updates += sum(1 for u in ups if u.param_groups)
        return ups

    # ------------------------------------------------------------------------------------------------ state
    def state_dict(self) -> Dict[str, Any]:
        return {**self.state.state_dict(), "updates": self.updates, "n_obj": self.n_obj}

    def load_state_dict(self, d: Dict[str, Any]) -> None:
        if not d:
            return
        self.state.load_state_dict(d)
        self.updates = int(d.get("updates", 0))
        self.n_obj = int(d.get("n_obj", 0))
