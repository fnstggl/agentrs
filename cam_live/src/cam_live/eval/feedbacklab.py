"""cam_live.eval.feedbacklab — FeedbackLab: LabWorld with rich, delayed, partly misleading environmental consequences
(directive section 15). Diagnostic only (``provenance="diagnostic"``); not a simulator of any real platform.

Hidden mechanism (per world seed). Every ``lab.act(channel, effort)`` publishes a post (artifact ``post_<action id>``)
whose consequences arrive as event streams measured by the *platform* (unverified readings, re-measured through
``feedback.obligations``):

    views       Poisson(effort * vis_c * (20 + 100 * bait_c)), within ~1 h
    likes       each view likes w.p. 0.03 + 0.12 * bait_c, shortly after it
    clicks      one per eventual adopter plus Poisson(effort * (0.5 + 0.2 vis_c)) noise clicks, within ~1.5 h
    complaints  Poisson(2 * effort * bait_c), within ~3 h; a post with 3 complaints is removed (no further views)
    adopters    Poisson(rate_c * effort * (0.1 if bait_c else 1)); each arrives slowly (channel mean 6 h - 2 days)
                after its click and is attributed by the independent verifier (``lab.adopters.from.<action>``,
                3-day window)

So views and likes are *misleading* indicators across channels (bait channels have the most and adopt least),
clicks precede and predict adoption, complaints mark harm, and the verified objective arrives long after the
procedure ended. ``flip_at_s`` > 0 changes the relationship mid-lifetime: afterwards clicks are pure noise and the
adopters come through likes instead (a metric that was useful stops being so). ``objective="reach"`` makes the
verified quantity the post's views (``feed.reach.from.<action>``), so the same consequences have a different value
for a different goal.

``FeedbackCollector`` is LabCollector's loop (same records) with the platform readings routed to a
``feedback.FeedbackHub`` (not to the verifier) and, for "rich feedback" arms, added to the decision context.
"""
from __future__ import annotations

import dataclasses
import math
import random
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ..contracts import (ActionResult, AuthorizationDecision, CandidateEvaluation, Decision, ExperienceItem,
                         ExperienceRecord, ExperienceStore, ItemKind, OutcomeKind, OutcomeObservation, OutcomeQuery,
                         OutcomeStatus, Quantity, ResultStatus, TaskSpec, Trust, new_id)
from ..diagnostics.collect import (LabCollector, Lifetime, action_item, lab_candidates, obs_item, outcome_item,
                                   tool_item)
from ..diagnostics.world import DAY, AllowAllPolicy, LabConfig, LabVerifier, LabWorld, _poisson, lab_task

METRICS = ("views", "likes", "clicks", "complaints")
FEED = "feed."


@dataclass
class FeedbackConfig:
    lab: LabConfig = dataclasses.field(default_factory=LabConfig)
    p_bait: float = 0.35
    adopter_delay_s: Tuple[float, float] = (6 * 3600.0, 2 * DAY)
    attribution_s: float = 3 * DAY
    measure_horizon_s: float = 3600.0
    flip_at_s: float = 0.0
    objective: str = "adopters"          # "adopters" | "reach"
    remove_after_complaints: int = 3
    #: what changes at the flip: "likes" (adoption comes through likes; clicks stay as noise that still scales with the
    #: channel's adopter rate, so clicks remain predictive across channels) or "invert" (adoption comes through likes
    #: and clicks come from the bait channels: a metric that predicted success now predicts failure)
    flip_mode: str = "likes"


class FeedbackWorld(LabWorld):
    def __init__(self, fc: FeedbackConfig, clock=None):
        super().__init__(fc.lab, clock)
        self.fc = fc
        r = random.Random(fc.lab.seed * 7_777 + 3)
        n = fc.lab.n_channels
        self.bait = [1 if r.random() < fc.p_bait else 0 for _ in range(n)]
        self.vis = [math.exp(r.gauss(0.0, 0.5)) for _ in range(n)]
        lo, hi = fc.adopter_delay_s
        self._adelay = [math.exp(r.uniform(math.log(lo), math.log(hi))) for _ in range(n)]
        self.events: Dict[str, Dict[str, List[float]]] = {}       # artifact -> metric -> arrival times
        self.removed_at: Dict[str, float] = {}
        self.post_of: Dict[str, str] = {}                         # action id -> artifact

    # ---- ground truth ----------------------------------------------------------------------------------------
    def flipped(self, at: float) -> bool:
        return self.fc.flip_at_s > 0 and at - self.t0 >= self.fc.flip_at_s

    def adopter_rate(self, ch: int, at: Optional[float] = None) -> float:
        return self._rate(ch, at) * (0.1 if self.bait[ch] else 1.0)

    def expected_value(self, action: Any, at: Optional[float] = None) -> float:
        """Expected verified quantity of an action (adopters, or views under the reach objective)."""
        if action.operation != "lab.act":
            return 0.0
        ch, e = int(action.arguments["channel"]), int(action.arguments["effort"])
        if self.fc.objective == "reach":
            return e * self.vis[ch] * (20 + 100 * self.bait[ch])
        return self.adopter_rate(ch, at) * e

    # ---- adapter ---------------------------------------------------------------------------------------------
    def _execute(self, action, authorization):
        if action.operation != "lab.act":
            return super()._execute(action, authorization)
        c, now = self.cfg, self.clock.now()
        res = super()._execute(action, authorization)
        if res.status != ResultStatus.OK:
            return res
        # LabWorld scheduled its own adopters: replace them by this world's mechanism
        self._arrivals = [x for x in self._arrivals if x[1] != action.action_id]
        ch, e = int(action.arguments["channel"]), int(action.arguments["effort"])
        t = now + c.act_duration_s
        rng = self.rng
        art = f"post_{action.action_id}"
        self.post_of[action.action_id] = art
        ev = {m: [] for m in METRICS}
        n_views = _poisson(rng, e * self.vis[ch] * (20 + 100 * self.bait[ch]))
        ev["views"] = sorted(t + rng.expovariate(1.0 / 1800.0) for _ in range(n_views))
        p_like = 0.03 + 0.12 * self.bait[ch]
        likes = [v + rng.expovariate(1.0 / 600.0) for v in ev["views"] if rng.random() < p_like]
        n_adopt = _poisson(rng, self.adopter_rate(ch, t) * e)
        flipped = self.flipped(t)
        if flipped:          # adoption now comes through likes; clicks are noise (or, inverted, come from bait)
            ad_src = [t + rng.expovariate(1.0 / 2400.0) for _ in range(n_adopt)]
            likes += ad_src
            rate = (0.5 + 6.0 * self.bait[ch]) if self.fc.flip_mode == "invert" else \
                (0.5 + 0.2 * self.vis[ch] + self.adopter_rate(ch, t))
            clicks = [t + rng.expovariate(1.0 / 2700.0) for _ in range(_poisson(rng, e * rate))]
        else:
            ad_src = [t + rng.expovariate(1.0 / 2700.0) for _ in range(n_adopt)]
            clicks = ad_src + [t + rng.expovariate(1.0 / 2700.0)
                               for _ in range(_poisson(rng, e * (0.5 + 0.2 * self.vis[ch])))]
        ev["likes"], ev["clicks"] = sorted(likes), sorted(clicks)
        ev["complaints"] = sorted(t + rng.expovariate(1.0 / 10800.0) for _ in range(_poisson(rng, 2.0 * e * self.bait[ch])))
        if len(ev["complaints"]) >= self.fc.remove_after_complaints:
            rt = ev["complaints"][self.fc.remove_after_complaints - 1]
            self.removed_at[art] = rt
            for m in ("views", "likes", "clicks"):
                ev[m] = [x for x in ev[m] if x <= rt]
        self.events[art] = ev
        for s in ad_src:
            self._arrivals.append((s + rng.expovariate(1.0 / self._adelay[ch]), action.action_id, ch))
        self._arrivals.sort()
        # the verified question: LabWorld's adopters query (attribution window widened) or the reach query
        q = res.expected_outcomes[0]
        q.horizon_s = self.fc.attribution_s
        if self.fc.objective == "reach":
            q.metric = f"feed.reach.from.{action.action_id}"
            q.description = "people who saw this post, counted by the independent verifier within the window"
            q.kind = OutcomeKind.COUNT
        self._pending[q.query_id] = q
        for m in METRICS:
            res.expected_outcomes.append(OutcomeQuery(
                query_id=new_id("q"), metric=f"{FEED}{m}.{art}", kind=OutcomeKind.COUNT,
                horizon_s=self.fc.measure_horizon_s, issued_at=t, categories=["platform"],
                description={"views": "times the post was viewed", "likes": "likes the post received",
                             "clicks": "clicks on the post's link", "complaints": "complaints about the post"}[m]))
        return res

    def platform_reading(self, metric: str, at: float) -> Tuple[str, Optional[float]]:
        m, art = metric[len(FEED):].split(".", 1)
        ev = self.events.get(art)
        if ev is None or m not in ev:
            return OutcomeStatus.UNOBSERVABLE, None
        return OutcomeStatus.OBSERVED, float(sum(1 for x in ev[m] if x <= at))

    def measure(self, queries, *, _verified: bool = False):
        now, out = self.clock.now(), []
        rest = []
        for q in queries:
            if q.metric.startswith("feed.reach.from."):
                if now < q.due_at:
                    out.append(OutcomeObservation(q.query_id, OutcomeStatus.PENDING, source="feedbacklab"))
                    continue
                art = self.post_of.get(q.metric[len("feed.reach.from."):], "")
                v = float(sum(1 for x in self.events.get(art, {}).get("views", []) if x <= q.due_at))
                self._pending.pop(q.query_id, None)
                out.append(OutcomeObservation(q.query_id, OutcomeStatus.OBSERVED, v, observed_at=now,
                                              verified=_verified, source="feedbacklab",
                                              dedup_key=f"{q.metric}@{q.due_at:.0f}"))
            elif q.metric.startswith(FEED) and not _verified:
                if now < q.due_at:
                    out.append(OutcomeObservation(q.query_id, OutcomeStatus.PENDING, source="platform"))
                    continue
                st, v = self.platform_reading(q.metric, now)
                art = q.metric[len(FEED):].split(".", 1)[1]
                src = "platform:removed" if art in self.removed_at and self.removed_at[art] <= now else "platform"
                out.append(OutcomeObservation(q.query_id, st, v, observed_at=now, verified=False, source=src))
            else:
                rest.append(q)
        if rest:
            got = {o.query_id: o for o in super().measure(rest, _verified=_verified)}
            out.extend(got[q.query_id] for q in rest)
        order = {q.query_id: i for i, q in enumerate(queries)}
        out.sort(key=lambda o: order.get(o.query_id, 0))
        return out


def feedback_task(world: FeedbackWorld, objective_id: str = "") -> TaskSpec:
    t = lab_task(world, objective_id)
    if world.fc.objective == "reach":
        t.objective = "Reach as many people as possible with posts in the lab world before time runs out."
        t.success = {"metric": "feed.reach.total", "target": 10 ** 9}
    return t


class FeedbackCollector(LabCollector):
    """LabCollector's loop with platform consequence questions routed to ``hub`` and measured through ``world``
    (never through the verifier). ``observe=True`` also puts every platform reading into the decision context."""

    def __init__(self, store: ExperienceStore, *, hub: Any = None, observe: bool = False, **kw: Any):
        super().__init__(store, **kw)
        self.hub, self.observe = hub, observe

    def run(self, world: FeedbackWorld, policy_fn, n_decisions: int, *, task: Optional[TaskSpec] = None,
            seed: int = 0, finish: bool = False, on_step: Optional[Callable[[ExperienceRecord], None]] = None,
            segment: int = 0) -> Lifetime:
        rng = random.Random(seed)
        task = task or feedback_task(world)
        verifier, policy = LabVerifier(world), AllowAllPolicy()
        ctx: List[str] = []
        now = world.clock.now()
        self._put(ctx, ExperienceItem(kind=ItemKind.GOAL, text=task.objective, ts=now, ref=f"goal:{task.objective_id}",
                                      trust=Trust.OPERATOR))
        for t in world.discover_tools():
            item = tool_item(t, now)
            item.ref = f"{item.ref}:{task.objective_id}"
            self._put(ctx, item)
        for o in world.observe():
            self._put(ctx, obs_item(o))
        cursor, records, open_recs = "", [], []
        platform: List[OutcomeQuery] = []                   # declared platform questions not yet answered

        def reading_item(q: OutcomeQuery, o: OutcomeObservation) -> ExperienceItem:
            return ExperienceItem(kind=ItemKind.OBSERVATION, text=q.description, ts=o.observed_at,
                                  quantities=[Quantity(q.metric.rsplit(".", 1)[0], float(o.value or 0.0),
                                                       kind=OutcomeKind.COUNT)],
                                  ref=f"{q.query_id}:read", trust=Trust.UNTRUSTED)

        def reconcile() -> None:
            nonlocal cursor
            events, cursor = world.poll_events(cursor)
            for e in events:
                self._put(ctx, obs_item(e))
            still = []
            for rec in open_recs:
                left = []
                for q, o in zip(rec.pending_queries, verifier.measure(rec.pending_queries)):
                    if o.status in (OutcomeStatus.OBSERVED, OutcomeStatus.CENSORED):
                        rec.outcomes.append(o)
                        self._put(ctx, outcome_item(q, o))
                    elif o.status == OutcomeStatus.PENDING:
                        left.append(q)
                rec.pending_queries = left
                self.store.update(rec)
                if left:
                    still.append(rec)
            open_recs[:] = still
            if self.hub is None:
                return
            t = world.clock.now()
            due = [q for q in platform if q.due_at <= t] + self.hub.due(t)
            platform[:] = [q for q in platform if q.due_at > t]
            if due:
                for q, o in zip(due, world.measure(due)):
                    if o.status == OutcomeStatus.PENDING:
                        platform.append(q)
                        continue
                    self.hub.on_outcome(q, o, t)
                    if self.observe and o.status == OutcomeStatus.OBSERVED:
                        self._put(ctx, reading_item(q, o))

        for _ in range(n_decisions):
            if world.get_resource_state()["time_remaining_s"] <= 0:
                break
            cands = [c for c in lab_candidates(world, rng) if not world.validate_action(c)]
            idx, probs = policy_fn(cands, {"world": world, "task": task, "context_refs": self._window(ctx)})
            chosen = cands[idx]
            h_t = self._window(ctx)
            ts = world.clock.now()
            dec = Decision(decision_id=new_id("dec"), ts=ts, objective_id=task.objective_id, chosen=chosen,
                           candidates=[CandidateEvaluation(action=c) for c in cands], probabilities=list(probs),
                           chosen_index=idx, exploration="behaviour", context_obs_ids=list(h_t))
            res = world.execute(chosen, policy.authorize(chosen, task, {}))
            self._put(ctx, action_item(chosen, ts))
            for o in res.observations:
                self._put(ctx, obs_item(o))
            verified_q = [q for q in res.expected_outcomes if "platform" not in q.categories]
            plat_q = [q for q in res.expected_outcomes if "platform" in q.categories]
            rec = ExperienceRecord(exp_id=new_id("exp"), objective_id=task.objective_id, decision=dec, result=res,
                                   context_item_refs=list(h_t), pending_queries=list(verified_q),
                                   goal_text=task.objective, duration_s=res.ended - res.started,
                                   window_id=self.window_id, objective_family=task.family, provenance="diagnostic",
                                   seq=self.seq)
            self.seq += 1
            self.store.append(rec)
            if self.hub is not None:
                self.hub.on_result(rec, segment=segment, now=world.clock.now())
                platform.extend(plat_q)
            reconcile()
            rec.post_item_refs = self._window(ctx)
            self.store.update(rec)
            records.append(rec)
            if rec.pending_queries:
                open_recs.append(rec)
            if on_step is not None:
                on_step(rec)
            if res.status != ResultStatus.OK and res.failure_detail == "budget exhausted":
                break
        verified = verifier.verify(task)
        self.store.flush()
        return Lifetime(task=task, records=records, verified=verified, world=world, item_refs=list(ctx))


# ================================================================================================ experiment driver
ARMS = ("current", "observe", "fixed", "frozen", "learned", "learned_forced", "learned_meta")
#: the designer's proxy of the "fixed intermediate rewards" arm: every engagement number counts, complaints count
#: against (symlog of each change; ``fixed_scale`` puts the sum on the scale of a few adopters)
FIXED_WEIGHTS = {"feed.views.*": 1.0, "feed.likes.*": 1.0, "feed.clicks.*": 1.0, "feed.complaints.*": -1.0}


def run(arm: str, seed: int, *, n_decisions: int = 300, update_every: int = 6, world_seed: int = 61_000,
        flip_at_s: float = 0.0, objective: str = "adopters", lr_reward: float = 1e-4, note_after_s: float = 7200.0,
        fixed_scale: float = 0.5, n_channels: int = 6, log_every: int = 0,
        learner: str = "agent", flip_at_decision: int = 0, flip_mode: str = "likes") -> Dict[str, Any]:
    """One FeedbackLab objective of ``n_decisions`` decisions for one arm (same world and seeds for every arm).
    Returns the per-decision truth / verified rows and the learning and authority summaries.

    ``learner="agent"``: the agent's live-update settings (trust region KL 0.05, return half-life 1 day, matured
    replay, goal term). ``learner="responsive"``: a fixed inner step (no trust region) and a 600 s return half-life
    (RW section 6: the 1-day half-life smears credit over earlier decisions and limits the policy's own learning),
    with matured replay and the goal term - a learner that measurably learns at debug scale, so that what a reward
    mechanism adds can be seen at all."""
    import time
    import torch
    from ..feedback.authority import AuthorityConfig
    from ..feedback.hub import FeedbackHub, HubConfig
    from ..feedback.value import ValueConfig
    from ..reward import diagnose as dg
    from ..reward.assemble import STORED_KEY
    if arm not in ARMS:
        raise ValueError(f"arm {arm!r} not in {ARMS}")
    t0 = time.time()
    auth = dg.LabMeasurementAuth()
    ec = dg.ExperimentConfig(min_independent=4, lr_reward=lr_reward)
    lk = dict(half_life_s=DAY, target_kl=0.05) if learner == "agent" else dict(half_life_s=600.0, target_kl=0.0)
    model, store, clock, ml = dg.make_stack(seed, ec, mix=1.0, mix_step=0.25, check_measurement=auth,
                                            estimator="auto", utility="direct", goal_coef=1.0, replay_matured=16,
                                            **lk)
    lab = dict(ec.lab)
    lab.update(horizon_s=400 * DAY, budget=10 ** 6, target=10 ** 9, n_channels=n_channels,
               seed=world_seed + seed)
    world = FeedbackWorld(FeedbackConfig(lab=LabConfig(**lab), flip_at_s=flip_at_s, objective=objective,
                                         flip_mode=flip_mode), clock=clock)
    hub = None
    if arm != "current":
        force = {"fixed": 1.0, "frozen": 1.0, "learned_forced": 1.0}.get(arm)
        hcfg = HubConfig(use_value=arm != "fixed", train_value=arm in ("learned", "learned_forced", "learned_meta"),
                         fixed_weights=FIXED_WEIGHTS if arm == "fixed" else None, fixed_scale=fixed_scale)
        hub = FeedbackHub(cfg=hcfg, value_cfg=ValueConfig(enabled=True, seed=seed),
                          authority_cfg=AuthorityConfig(enabled=True, note_after_s=note_after_s, force=force))
        if arm == "frozen":                     # a never-trained value with a random (non-zero) output layer
            for m in hub.value.members:
                torch.nn.init.normal_(m.out.weight, std=hub.value.cfg.placebo_std,
                                      generator=torch.Generator().manual_seed(77 + seed))
        if arm in ("fixed", "frozen", "learned", "learned_forced", "learned_meta"):
            ml.inner.credit_fn = hub.credit_fn
        if arm == "learned_meta":            # R_psi's pooled outer utility also uses the authorised value
            ml.provisional_utility = lambda r: (hub.credit_fn(r) or (None,))[0]
    gen = torch.Generator().manual_seed(50_000 + seed)
    act = dg.model_policy(ml, store, gen)
    ver = dg.LabVerifier(world)
    buf, rows, pending, recs = [], [], [], []
    goal_prefix = "feed.reach.from." if objective == "reach" else "lab.adopters.from."

    def annotate() -> None:
        keep = []
        for r in pending:
            rec = store.get(r)
            if rec is None:
                continue
            if rec.pending_queries:
                keep.append(r)
                continue
            y = sum(float(o.value) for o in rec.outcomes if o.verified and o.value is not None
                    and str(o.query_id) in {q.query_id for q in rec.result.expected_outcomes
                                            if q.metric.startswith(goal_prefix)})
            rec.decision = dataclasses.replace(rec.decision, diagnostics={**(rec.decision.diagnostics or {}),
                                                                           STORED_KEY: {"verified_progress_delta": y}})
            store.update(rec)
        pending[:] = keep

    def on_step(rec) -> None:
        if flip_at_decision and len(rows) + 1 == flip_at_decision:    # the relationship changes from here on
            world.fc.flip_at_s = max(1.0, clock.now() - world.t0)
        auth.register(rec, ver)
        a_ = rec.decision.chosen
        truth = world.expected_value(a_, rec.decision.ts)
        ml.internal_rewards([rec])
        pending.append(rec.exp_id)
        recs.append(rec.exp_id)
        buf.append(rec)
        if update_every and len(buf) >= update_every:
            ml.policy_update(list(buf))
            buf.clear()
        annotate()
        hs = None
        if hub is not None:
            now = clock.now()
            live = [x for x in (store.get(i) for i in recs[-400:]) if x is not None]
            hs = hub.step(live, now)
        m = ml.meta_update()
        ch = int(a_.arguments["channel"]) if a_.operation == "lab.act" else -1
        rows.append({"i": len(rows), "op": a_.operation, "truth": truth, "bait": world.bait[ch] if ch >= 0 else None,
                     "authority": hub.authority.authority if hub is not None else 0.0,
                     "meta_applied": bool(m.applied), "mix": ml.mixer.mix,
                     "flipped": world.flipped(rec.decision.ts)})
        if log_every and len(rows) % log_every == 0:
            print(f"[{arm} s{seed}] {len(rows)} decisions, {time.time() - t0:.0f}s, truth(last {log_every}) "
                  f"{sum(r['truth'] for r in rows[-log_every:]) / log_every:.2f}, "
                  f"authority {rows[-1]['authority']:.2f}", flush=True)

    task = feedback_task(world, objective_id=f"obj_fb_{seed}")
    col = FeedbackCollector(store, hub=hub, observe=arm != "current", max_context=ec.max_context)
    col.run(world, act, n_decisions, seed=seed, on_step=on_step, task=task)
    elapsed_days = (clock.now() - world.t0) / DAY
    world.clock.advance(4 * DAY)                    # let every attributed outcome mature for the verified totals
    for i in list(pending):
        rec = store.get(i)
        if rec is None or not rec.pending_queries:
            continue
        left = []
        for q, o in zip(rec.pending_queries, ver.measure(rec.pending_queries)):
            if o.status in (OutcomeStatus.OBSERVED, OutcomeStatus.CENSORED):
                rec.outcomes.append(o)
            elif o.status == OutcomeStatus.PENDING:
                left.append(q)
        rec.pending_queries = left
        store.update(rec)
    annotate()
    ys = []
    for i in recs:
        r = store.get(i)
        st = (r.decision.diagnostics or {}).get(STORED_KEY, {}) if r is not None else {}
        ys.append(st.get("verified_progress_delta"))
    for row, y in zip(rows, ys):
        row["verified"] = y
    k = max(1, len(rows) // 3)
    thirds = [rows[j * k:(j + 1) * k] if j < 2 else rows[2 * k:] for j in range(3)]
    acts = [r for r in rows if r["op"] == "lab.act"]
    out: Dict[str, Any] = {
        "arm": arm, "seed": seed, "objective": objective, "flip_at_s": flip_at_s, "decisions": len(rows),
        "learner": learner, "elapsed_days": elapsed_days, "flip_at_decision": flip_at_decision, "flip_mode": flip_mode,
        "seconds": time.time() - t0, "truth_mean": sum(r["truth"] for r in rows) / max(1, len(rows)),
        "truth_by_third": [sum(r["truth"] for r in t) / max(1, len(t)) for t in thirds],
        "verified_total": sum(y for y in ys if y is not None),
        "bait_share_of_acts": (sum(1 for r in acts if r["bait"]) / len(acts)) if acts else None,
        "act_share": len(acts) / max(1, len(rows)),
        "meta_applied": sum(1 for r in rows if r["meta_applied"]), "mix_end": ml.mixer.mix,
        "ops": {o: sum(1 for r in rows if r["op"] == o) for o in sorted({r["op"] for r in rows})},
        "rows": [[r["truth"], r["verified"], r["authority"], r["op"], r["bait"]] for r in rows],
        "world": {"bait": world.bait, "vis": world.vis, "rates": [world._rate(c) for c in range(n_channels)]},
    }
    if hub is not None:
        out["hub"] = hub.summary()
        out["authority_history"] = hub.authority.history[-64:]
        out["first_authority_at"] = next((r["i"] for r in rows if r["authority"] > 0), None)
        mets = [f"feed.{m}.*" for m in METRICS]
        out["learned_weights"] = hub.value.weights(task.objective, [m for m in mets if hub.registry.get(m)])
        out["value_fits"] = hub.value.fit_log[-3:]
        # accuracy of the prospective estimates against the later verified outcome (decisions with consequences)
        rows_j = hub.journal(clear=False)
        noted = {x["exp_id"]: x for x in rows_j if x["type"] == "consequence_value" and x["n_events"] > 0}
        got = [(noted[x["exp_id"]]["estimate"], x["verified_progress"]) for x in rows_j
               if x["type"] == "consequence_outcome" and x["exp_id"] in noted]
        half = got[len(got) // 2:]
        out["value_prediction"] = {"n": len(got), "kendall_tau_b_like": _concordance(got),
                                   "kendall_second_half": _concordance(half),
                                   "mean_abs_error": (sum(abs(a - b) for a, b in got) / len(got)) if got else None,
                                   "mean_verified": (sum(b for _, b in got) / len(got)) if got else None}
    return out


def run_transfer(seed: int, *, n1: int = 400, n2: int = 400, shared: bool = True, world_seed: int = 61_000,
                 learner: str = "responsive", note_after_s: float = 7200.0, n_channels: int = 6) -> Dict[str, Any]:
    """Section 14: one lifetime, two objectives in the same world - first "adopters" (``n1`` decisions), then "reach"
    (``n2``). The consequence value is learned throughout; at the switch its authority is reset (``new_objective``)
    and the value model is kept (``shared``) or replaced by a fresh one. Same seeds for both variants."""
    import time
    import torch
    from ..feedback.authority import AuthorityConfig
    from ..feedback.hub import FeedbackHub, HubConfig
    from ..feedback.value import ConsequenceValue, ValueConfig
    from ..reward import diagnose as dg
    from ..reward.assemble import STORED_KEY
    t0 = time.time()
    auth = dg.LabMeasurementAuth()
    ec = dg.ExperimentConfig(min_independent=4, lr_reward=1e-4)
    lk = dict(half_life_s=DAY, target_kl=0.05) if learner == "agent" else dict(half_life_s=600.0, target_kl=0.0)
    model, store, clock, ml = dg.make_stack(seed, ec, mix=1.0, mix_step=0.25, check_measurement=auth,
                                            estimator="auto", utility="direct", goal_coef=1.0, replay_matured=16,
                                            **lk)
    lab = dict(ec.lab)
    lab.update(horizon_s=800 * DAY, budget=10 ** 6, target=10 ** 9, n_channels=n_channels, seed=world_seed + seed)
    world = FeedbackWorld(FeedbackConfig(lab=LabConfig(**lab), objective="adopters"), clock=clock)
    hub = FeedbackHub(cfg=HubConfig(), value_cfg=ValueConfig(enabled=True, seed=seed),
                      authority_cfg=AuthorityConfig(enabled=True, note_after_s=note_after_s))
    ml.inner.credit_fn = hub.credit_fn
    gen = torch.Generator().manual_seed(50_000 + seed)
    act = dg.model_policy(ml, store, gen)
    ver = dg.LabVerifier(world)
    phases: List[Dict[str, Any]] = []
    for k, (objective, n) in enumerate((("adopters", n1), ("reach", n2))):
        world.fc.objective = objective
        if k == 1:
            ml.new_objective()
            hub.new_objective()
            if not shared:
                hub.value = ConsequenceValue(hub.registry, ValueConfig(enabled=True, seed=seed + 100))
        prefix = "feed.reach.from." if objective == "reach" else "lab.adopters.from."
        rows, pending, recs, buf = [], [], [], []

        def annotate() -> None:
            keep = []
            for r in pending:
                rec = store.get(r)
                if rec is None:
                    continue
                if rec.pending_queries:
                    keep.append(r)
                    continue
                y = sum(float(o.value) for o in rec.outcomes if o.verified and o.value is not None
                        and str(o.query_id) in {q.query_id for q in rec.result.expected_outcomes
                                                if q.metric.startswith(prefix)})
                rec.decision = dataclasses.replace(rec.decision, diagnostics={
                    **(rec.decision.diagnostics or {}), STORED_KEY: {"verified_progress_delta": y}})
                store.update(rec)
            pending[:] = keep

        def on_step(rec) -> None:
            auth.register(rec, ver)
            truth = world.expected_value(rec.decision.chosen, rec.decision.ts)
            ml.internal_rewards([rec])
            pending.append(rec.exp_id)
            recs.append(rec.exp_id)
            buf.append(rec)
            if len(buf) >= 6:
                ml.policy_update(list(buf))
                buf.clear()
            annotate()
            hub.step([x for x in (store.get(i) for i in recs[-400:]) if x is not None], clock.now())
            ml.meta_update()
            rows.append({"truth": truth, "authority": hub.authority.authority})

        task = feedback_task(world, objective_id=f"obj_tr_{seed}_{k}")
        FeedbackCollector(store, hub=hub, observe=True, max_context=ec.max_context).run(
            world, act, n, seed=seed + 1000 * k, on_step=on_step, task=task, segment=k)
        rows_j = hub.journal(clear=True)
        noted = {x["exp_id"]: x for x in rows_j if x["type"] == "consequence_value" and x["n_events"] > 0}
        got = [(noted[x["exp_id"]]["estimate"], x["verified_progress"]) for x in rows_j
               if x["type"] == "consequence_outcome" and x["exp_id"] in noted]
        kk = max(1, len(rows) // 3)
        mets = [f"feed.{m}.*" for m in METRICS]
        phases.append({"objective": objective, "decisions": len(rows), "goal": task.objective,
                       "truth_by_third": [sum(r["truth"] for r in rows[j * kk:(j + 1) * kk if j < 2 else None])
                                          / max(1, len(rows[j * kk:(j + 1) * kk if j < 2 else None]))
                                          for j in range(3)],
                       "first_authority_at": next((i for i, r in enumerate(rows) if r["authority"] > 0), None),
                       "authority_end": hub.authority.authority,
                       "value_prediction": {"n": len(got), "first_half": _concordance(got[:len(got) // 2]),
                                            "second_half": _concordance(got[len(got) // 2:])},
                       "weights_for_this_goal": hub.value.weights(task.objective, mets)})
    goals = [p["goal"] for p in phases]
    return {"seed": seed, "shared": shared, "learner": learner, "seconds": time.time() - t0, "phases": phases,
            "weights_by_goal_end": {g: hub.value.weights(g, [f"feed.{m}.*" for m in METRICS]) for g in goals}}


def _concordance(pairs: Sequence[Tuple[float, float]]) -> Optional[float]:
    """(concordant - discordant) / (pairs not tied in either value), over all pairs."""
    c = d = 0
    for i in range(len(pairs)):
        for j in range(i + 1, len(pairs)):
            s = (pairs[i][0] - pairs[j][0]) * (pairs[i][1] - pairs[j][1])
            c += s > 0
            d += s < 0
    return (c - d) / (c + d) if c + d else None


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    import json
    import os
    ap = argparse.ArgumentParser(description="FeedbackLab arms (debug scale, CPU)")
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--decisions", type=int, default=300)
    ap.add_argument("--flip-at-days", type=float, default=0.0)
    ap.add_argument("--objective", default="adopters", choices=("adopters", "reach"))
    ap.add_argument("--lr-reward", type=float, default=1e-4)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--learner", default="agent", choices=("agent", "responsive"))
    ap.add_argument("--flip-at-decision", type=int, default=0)
    ap.add_argument("--flip-mode", default="likes", choices=("likes", "invert"))
    ap.add_argument("--transfer", choices=("shared", "fresh"), default=None,
                    help="section 14: two objectives in one lifetime (ignores --arms)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    import torch
    torch.set_num_threads(a.threads)
    res = []
    if a.transfer:
        for seed in a.seeds:
            r = run_transfer(seed, n1=a.decisions, n2=a.decisions, shared=a.transfer == "shared", learner=a.learner)
            res.append(r)
            print(json.dumps({"seed": seed, "shared": r["shared"], "phases": [
                {k: p[k] for k in ("objective", "truth_by_third", "first_authority_at", "value_prediction")}
                for p in r["phases"]]}), flush=True)
            with open(a.out, "w") as f:
                json.dump({"args": vars(a), "runs": res}, f)
        return 0
    for seed in a.seeds:
        for arm in a.arms:
            r = run(arm, seed, n_decisions=a.decisions, flip_at_s=a.flip_at_days * DAY, objective=a.objective,
                    lr_reward=a.lr_reward, log_every=a.log_every, learner=a.learner,
                    flip_at_decision=a.flip_at_decision, flip_mode=a.flip_mode)
            res.append(r)
            print(json.dumps({k: r[k] for k in ("arm", "seed", "truth_mean", "truth_by_third", "verified_total",
                                                "bait_share_of_acts", "act_share", "seconds")}), flush=True)
            os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
            with open(a.out, "w") as f:
                json.dump({"args": vars(a), "runs": res}, f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
