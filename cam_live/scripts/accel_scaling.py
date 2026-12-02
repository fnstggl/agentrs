"""ACCEL scaling study (items 9-10: incremental lifetime processing, replay / store efficiency): synthetic experience
stores with the real schema at increasing sizes, and the time / memory of every routine learning-path operation that
touches history on them (CPU, debug model).

    PYTHONPATH=src CUDA_VISIBLE_DEVICES="" nice -n 19 python scripts/accel_scaling.py build --n 10000 --out DIR
    ... accel_scaling.py measure --store DIR/store.sqlite --out RESULT.json [--switch name=value ...]
    ... accel_scaling.py parity --store DIR/store.sqlite [--switch name=value ...]

Store structure (one live provenance, the agent's credit wiring: segments of 16 top-level decisions):

* ``past-<k>``: closed objectives of 100 records whose outcomes all matured (a quarter of the records);
* ``life-closed``: a long closed objective whose return has not matured (three goal-relevant measurements still
  outstanding: the regime of live run 8 from 19:14 UTC; a quarter of the records);
* ``life-open``: the current, still open lifetime (half of the records).

Decisions are 60 s apart; ~10 % are lower-level decisions under the preceding top-level one. Every top-level decision
declares a goal-relevant query (horizon 5 min, 1 h, 6 h or 24 h: outcomes mature out of order and long after the
decision) and every other one a non-goal query (2 min). Outcomes are written through ``OutcomeLinker.reconcile`` in
time order (links, de-duplication, re-training queue with 64 predecessors), as in the live agent; queries due after the
last decision stay pending. Each decision has 5 candidates with a registered prediction on the executed one, 8 context
and 8 post items (one observation item per decision). Payload ~3-5 kB of JSON per record (``--pad`` adds a rationale
of that many characters to every candidate, e.g. to reach the live records' size for the decode measurement).
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import gc
import heapq
import json
import math
import os
import random
import shutil
import sys
import time
import tracemalloc
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import torch  # noqa: E402

from cam_live.config import CamLiveConfig  # noqa: E402
from cam_live.contracts import (ActionResult, ActionSpec, CandidateEvaluation, Decision, Distribution,  # noqa: E402
                                ExperienceItem, ExperienceRecord, ItemKind, Level, Observation, OutcomeKind,
                                OutcomeObservation, OutcomeQuery, OutcomeStatus, PredictionRecord, ResultStatus,
                                SimClock)
from cam_live.credit.learner import ContinualLearner, LearnerSettings  # noqa: E402
from cam_live.credit.links import OutcomeLinker  # noqa: E402
from cam_live.credit.replay import SqliteExperienceStore  # noqa: E402
from cam_live.learning_api import TIMESCALE_FREQUENT, UpdatePlan  # noqa: E402

T0 = 1_800_000_000.0
DT = 60.0
GOAL_HORIZONS = (300.0, 3600.0, 6 * 3600.0, 24 * 3600.0)
SEGMENT = 16


# ------------------------------------------------------------------------------------------------ store builder
def _record(oid: str, k: int, ts: float, rng: random.Random, *, parent: str, ctx: List[str], post: List[str],
            pad: int, goal_text: str, horizons: Sequence[float] = GOAL_HORIZONS) -> ExperienceRecord:
    n = 5
    level = Level.PRIMITIVE if parent else Level.INTERVENTION
    cands = [ActionSpec(action_id=f"act_{oid}_{k}_{j}", operation="lab.act", level=level,
                        arguments={"channel": j, "effort": rng.randint(1, 4)}, parent_decision_id=parent,
                        expected="the channel's yield rises", rationale=("r" * pad) if pad else "proposal " + str(j))
             for j in range(n)]
    w = [rng.random() + 0.05 for _ in range(n)]
    probs = [x / sum(w) for x in w]
    idx = rng.choices(range(n), weights=probs)[0]
    queries: List[OutcomeQuery] = []
    if not parent:
        queries.append(OutcomeQuery(query_id=f"qg_{oid}_{k}", metric=f"goal.yield.{oid}", kind=OutcomeKind.REAL,
                                    horizon_s=rng.choice(list(horizons)), issued_at=ts + 5.0,
                                    decision_id=f"dec_{oid}_{k}", goal_relevant=True,
                                    description="goal metric after the action"))
        if k % 2 == 0:
            queries.append(OutcomeQuery(query_id=f"qa_{oid}_{k}", metric=f"aux.latency.{oid}", kind=OutcomeKind.REAL,
                                        horizon_s=120.0, issued_at=ts + 5.0, decision_id=f"dec_{oid}_{k}",
                                        goal_relevant=False))
    evals = []
    for j, c in enumerate(cands):
        preds = []
        if j == idx and queries:
            q = queries[0]
            preds.append(PredictionRecord(prediction_id=f"pred_{oid}_{k}", query=q,
                                          dist=Distribution("normal", {"mu": 1.0, "sigma": 0.5}, mean=1.0, std=0.5),
                                          made_at=ts, decision_id=f"dec_{oid}_{k}", action_id=c.action_id,
                                          model_version="m0.0", nll=round(rng.uniform(0.2, 3.0), 4)))
        evals.append(CandidateEvaluation(action=c, predictions=preds, p_success=rng.random(), value=rng.gauss(0, 1),
                                         uncertainty=rng.random()))
    dec = Decision(decision_id=f"dec_{oid}_{k}", ts=ts, objective_id=oid, chosen=cands[idx], candidates=evals,
                   probabilities=probs, chosen_index=idx, exploration="thompson", context_obs_ids=list(ctx[-4:]),
                   model_version="m0.0", reward_version="r1", level=level,
                   rationale="chosen by expected value", diagnostics={"rule": "thompson", "n_candidates": n})
    obs = Observation(obs_id=f"obs_{oid}_{k}", ts=ts + 5.0, kind="tool_result", text=f"channel {idx} yielded",
                      parent_action_id=cands[idx].action_id)
    res = ActionResult(action_id=cands[idx].action_id, status=ResultStatus.OK, started=ts, ended=ts + 5.0,
                       observations=[obs], expected_outcomes=list(queries), verified=True)
    return ExperienceRecord(exp_id=f"exp_{oid}_{k}", objective_id=oid, decision=dec, result=res,
                            context_item_refs=list(ctx), post_item_refs=list(post), goal_text=goal_text,
                            pending_queries=list(queries), duration_s=5.0, objective_family="lab/scale",
                            provenance="live", reward_inputs={"life_step": k})


def plan_objectives(n: int) -> List[Tuple[str, int, str]]:
    """(objective id, records, kind) in time order; kind: matured | closed | open."""
    out: List[Tuple[str, int, str]] = []
    past = n // 4
    i = 0
    while past > 0:
        m = min(100, past)
        out.append((f"past-{i:04d}", m, "matured"))
        past -= m
        i += 1
    out.append(("life-closed", n // 4, "closed"))
    out.append(("life-open", n - sum(m for _, m, _ in out), "open"))
    return out


class Writer:
    """Appends decisions of one objective after another and matures outcomes in time order through the linker."""

    def __init__(self, store: SqliteExperienceStore, clock: SimClock, seed: int = 0, pad: int = 0,
                 horizons: Sequence[float] = GOAL_HORIZONS):
        self.st, self.clock, self.rng, self.pad = store, clock, random.Random(seed), pad
        self.horizons = tuple(horizons)
        self.linker = OutcomeLinker(store, clock=clock, retro_predecessors=64)
        self.due: List[Tuple[float, str, str, bool]] = []         # (due_at, query_id, objective, goal)
        self.withheld: set = set()                                # query ids that never mature (pending)
        self.k: Dict[str, int] = {}
        self.last_top: Dict[str, str] = {}
        self.items: List[str] = []
        self.n_outcomes = 0

    def _mature(self, until: float) -> int:
        n = 0
        batch: List[OutcomeObservation] = []
        while self.due and self.due[0][0] <= until:
            due, qid, oid, goal = heapq.heappop(self.due)
            if qid in self.withheld:
                continue
            v = round(self.rng.gauss(1.0 if goal else 0.2, 0.5), 4)
            batch.append(OutcomeObservation(query_id=qid, status=OutcomeStatus.OBSERVED, value=v,
                                            observed_at=due + self.rng.uniform(0.0, 30.0), verified=True,
                                            source="verifier", dedup_key=f"ev:{qid}"))
        if batch:
            self.clock.advance(max(0.0, until - self.clock.now()))
            rep = self.linker.reconcile(outcomes=batch)
            n = rep.outcomes_accepted
            self.n_outcomes += n
        return n

    def decide(self, oid: str, *, sub: bool = False, withhold_goal: bool = False) -> ExperienceRecord:
        k = self.k.get(oid, 0)
        self.k[oid] = k + 1
        ts = self.clock.now() + DT
        self._mature(ts - 1.0)
        self.clock.advance(max(0.0, ts - self.clock.now()))
        if not self.items or self.items[0] != f"goal:{oid}":
            pass
        goal_ref = f"goal:{oid}"
        if k == 0:
            self.st.put_item(ExperienceItem(kind=ItemKind.GOAL, text=f"raise the yield of objective {oid}", ts=ts - 1,
                                            ref=goal_ref, trust="operator"))
        ctx = [goal_ref] + self.items[-7:]
        item = ExperienceItem(kind=ItemKind.OBSERVATION, text=f"observation {oid} {k}: channel yield "
                              f"{self.rng.random():.3f}", ts=ts + 5.0, ref=f"item_{oid}_{k}")
        self.st.put_item(item)
        post = [goal_ref] + (self.items + [item.ref])[-7:]
        parent = self.last_top.get(oid, "") if sub else ""
        rec = _record(oid, k, ts, self.rng, parent=parent, ctx=ctx, post=post, pad=self.pad,
                      goal_text=f"raise the yield of objective {oid}", horizons=self.horizons)
        self.st.append(rec)
        self.items.append(item.ref)
        if not parent:
            self.last_top[oid] = rec.decision.decision_id
        for q in rec.pending_queries:
            heapq.heappush(self.due, (q.due_at, q.query_id, oid, q.goal_relevant))
            if withhold_goal and q.goal_relevant:
                self.withheld.add(q.query_id)
        return rec

    def objective(self, oid: str, n: int, kind: str) -> None:
        self.items = []
        for i in range(n):
            sub = i > 0 and self.rng.random() < 0.1
            withhold = kind == "closed" and i >= n - 8 and not sub and len(
                [q for q in self.withheld if f"_{oid}_" in q]) < 3
            self.decide(oid, sub=sub, withhold_goal=withhold)
        if kind == "matured":
            last = max((d for d, _, o, _ in self.due if o == oid), default=self.clock.now())
            self._mature(last + 31.0)          # its own outcomes all arrive (later decisions wait)
        if kind in ("matured", "closed"):
            self.st.put_objective_outcome(oid, status="achieved", value=1.0, evaluated_at=self.clock.now(),
                                          verified=True, body={"note": "synthetic"})


def build(path: str, n: int, *, seed: int = 0, pad: int = 0, horizons: Sequence[float] = GOAL_HORIZONS,
          store_kw: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if os.path.exists(path):
        raise FileExistsError(path)
    t0 = time.perf_counter()
    st = SqliteExperienceStore(path, durable=False, seed=seed, **(store_kw or {}))
    clock = SimClock(T0)
    w = Writer(st, clock, seed=seed, pad=pad, horizons=horizons)
    plan = plan_objectives(n)
    with st.batch():
        for oid, m, kind in plan:
            w.objective(oid, m, kind)
        w._mature(clock.now())
        st.pop_retrain([e for e, in st._q("SELECT DISTINCT exp_id FROM retrain_queue")])   # learn consumed them
    st.flush()
    meta = {"n": st.count(), "objectives": [(o, m, k) for o, m, k in plan], "now": clock.now(),
            "outcomes": w.n_outcomes, "pending_queries": len(st.pending_all()), "build_s": time.perf_counter() - t0,
            "bytes": os.path.getsize(path), "pad": pad, "horizons": list(horizons),
            "withheld": sorted(w.withheld)}
    st.close()
    with open(path + ".meta.json", "w") as fh:
        json.dump(meta, fh)
    return meta


# ------------------------------------------------------------------------------------------------ the learner
class RecordLocal:
    """A record-local ``LossProvider`` stand-in (eligibility only; no loss): the live agent registers 12 providers,
    each writing a training and a validation flag on every record of a refresh."""
    timescale = TIMESCALE_FREQUENT
    uses_batch = True
    needs_latents = False

    def __init__(self, name: str, pred: Callable[[ExperienceRecord], bool]):
        self.name, self.weight, self.pred = name, 1.0, pred

    def eligible(self, record: ExperienceRecord) -> bool:
        return bool(self.pred(record))

    def loss(self, model: Any, batch: Any, store: Any):
        return None, {}


def _matured(r: ExperienceRecord) -> bool:
    from cam_live.learning_api import matured_outcomes
    return bool(matured_outcomes(r))


LOCAL = {
    "world_model": lambda r: r.result is not None and (_matured(r) or bool(r.post_item_refs)),
    "fast_prior": _matured,
    "evaluator": lambda r: r.objective_id != "life-open",
    "world_model_adapters": lambda r: r.result is not None and bool(r.post_item_refs),
    "evaluator_adapters": lambda r: r.objective_id != "life-open",
    "content": lambda r: r.result is not None and bool(r.post_item_refs),
    "consequence": lambda r: r.result is not None,
    "lcl": lambda r: r.result is not None,
    "retention": lambda r: False,
}


@dataclasses.dataclass
class Lab:
    model: Any
    store: SqliteExperienceStore
    learner: ContinualLearner
    assigner: Any
    rudder: Any
    cocoa: Any
    clock: SimClock
    linker: OutcomeLinker


def build_lab(path: str, *, settings: Optional[Dict[str, Any]] = None, store_kw: Optional[Dict[str, Any]] = None,
              credit_kw: Optional[Dict[str, Any]] = None, now: Optional[float] = None, seed: int = 0) -> Lab:
    """The agent's credit wiring (``CamLiveAgent.__init__``) on the debug model: RUDDER and COCOA with their own
    trajectory encoders (``credit_kw``: CreditAssigner switches), segment units of 16, the segment split, experiments
    not held out."""
    from cam_live.credit.providers import CreditAssigner, HindsightProvider, ReturnDecompositionProvider, \
        TrajectoryEncoder
    from cam_live.credit.select import EstimatorSelector
    from cam_live.nn.model import build_model
    cfg = CamLiveConfig.debug()
    torch.manual_seed(seed)
    model = build_model(cfg)
    clock = SimClock(now or T0)
    st = SqliteExperienceStore(path, durable=False, seed=cfg.seed, **(store_kw or {}))
    enc = None
    rudder = ReturnDecompositionProvider(model, st, seed=cfg.seed, encoder=enc, d_model=64)
    cocoa = HindsightProvider(model, st, seed=cfg.seed, encoder=enc, d_hidden=64, d_key=32)
    assigner = CreditAssigner(model, st, rudder=rudder, cocoa=cocoa, selector=EstimatorSelector(clock=clock),
                              **(credit_kw or {}),
                              clock=clock, segment_decisions=SEGMENT)
    s = dict(val_split="segment", holdout_experiments=False)
    s.update(settings or {})
    learner = ContinualLearner(model, st, cfg, clock=clock, settings=LearnerSettings.from_cfg(cfg, **s),
                               credit=assigner)
    from cam_live.credit.labkit import WorldPredictionProvider
    learner.register(WorldPredictionProvider(model, seed=cfg.seed, name="world", head_name="world"))
    for name, pred in LOCAL.items():
        learner.register(RecordLocal(name, pred))
    learner.register(rudder)
    learner.register(cocoa)
    return Lab(model, st, learner, assigner, rudder, cocoa, clock, OutcomeLinker(st, clock=clock, retro_predecessors=64))


# ------------------------------------------------------------------------------------------------ measurement
class Counter:
    """Counts record decodes (``store._row``) and return computations while an operation runs."""

    def __init__(self, lab: Lab):
        self.lab = lab
        self.rows = 0
        st = lab.store
        self._orig = st._row

        def row(r, _o=self._orig):
            self.rows += 1
            return _o(r)
        st._row = row

    def snapshot(self) -> Dict[str, int]:
        ret = {p: dict(getattr(self.lab, p).returns.stats) for p in ("rudder", "cocoa")}
        enc = {p: dict(getattr(self.lab, p).encoder.stats) for p in ("rudder", "cocoa")}
        return {"rows": self.rows, "returns": ret, "encoder": enc}


def _delta(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
    for k, v in b.items():
        if isinstance(v, dict):
            out[k] = _delta(a.get(k, {}), v)
        else:
            out[k] = v - a.get(k, 0)
    return out


class Timer:
    def __init__(self, lab: Lab, mem: bool = False):
        self.lab, self.mem = lab, mem
        self.c = Counter(lab)
        self.rows: List[Dict[str, Any]] = []

    def run(self, name: str, fn: Callable[[], Any], *, repeat: int = 1, **info: Any) -> Any:
        out = None
        gc.collect()
        for i in range(repeat):
            s0 = self.c.snapshot()
            if self.mem:
                tracemalloc.start()
            t0, c0 = time.perf_counter(), time.process_time()
            out = fn()
            dt, cpu = time.perf_counter() - t0, time.process_time() - c0
            peak = None
            if self.mem:
                peak = tracemalloc.get_traced_memory()[1] / 2 ** 20
                tracemalloc.stop()
            row = {"op": name, "i": i, "s": round(dt, 6), "cpu": round(cpu, 6), "counts": _delta(s0, self.c.snapshot()),
                   **info}
            if peak is not None:
                row["peak_mb"] = round(peak, 3)
            if isinstance(out, dict) and len(json.dumps(out, default=str)) < 400:
                row["out"] = out
            self.rows.append(row)
            print(json.dumps(row, default=str), flush=True)
        return out


def decode_breakdown(st: SqliteExperienceStore, n: int = 300, seed: int = 0) -> Dict[str, Any]:
    """Per-record decode cost by stage on ``n`` random records: SQL fetch, part unpack (blob read + zlib + sha256 when
    a part is stored by reference), json.loads of the three parts, record_from_dict, the index check."""
    from cam_live.credit.replay import _COLS, _INDEX_CHECK, record_from_dict
    ids = [e for e, in st._q("SELECT exp_id FROM experiences ORDER BY seq")]
    rng = random.Random(seed)
    pick = rng.sample(ids, min(n, len(ids)))
    t = {"sql": 0.0, "unpack": 0.0, "json": 0.0, "from_dict": 0.0, "check": 0.0, "row_total": 0.0}
    nb = {"static": 0, "result": 0, "dyn": 0}
    blobs = 0
    m = len(_INDEX_CHECK)
    for e in pick:
        t0 = time.perf_counter()
        row = st._q(f"SELECT {_COLS} FROM experiences WHERE exp_id=?", (e,))[0]
        t1 = time.perf_counter()
        parts = row[m:m + 3]
        blobs += sum(1 for p in parts if p.startswith("blob:"))
        texts = [st._unpack(p) for p in parts]
        t2 = time.perf_counter()
        ds = [json.loads(x) for x in texts]
        t3 = time.perf_counter()
        d = ds[0]
        d.update(ds[1])
        d.update(ds[2])
        rec = record_from_dict(ExperienceRecord, d)
        t4 = time.perf_counter()
        for (col, get), v in zip(_INDEX_CHECK, row[:m]):
            _ = (v if v is not None else "") != get(rec)
        t5 = time.perf_counter()
        st._row(row)
        t6 = time.perf_counter()
        for k, x in zip(("sql", "unpack", "json", "from_dict", "check", "row_total"),
                        (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4, t6 - t5)):
            t[k] += x
        for k, x in zip(("static", "result", "dyn"), texts):
            nb[k] += len(x)
    k = len(pick)
    return {"n": k, "ms_per_record": {a: round(1e3 * b / k, 4) for a, b in t.items()},
            "bytes_per_record": {a: b // k for a, b in nb.items()}, "blob_parts": blobs}


def _ids_of(st: SqliteExperienceStore, oid: str) -> List[str]:
    return [e for e, in st._q("SELECT exp_id FROM experiences WHERE objective_id=? ORDER BY seq", (oid,))]


def _new_decisions(lab: Lab, w: "LiveWriter", k: int) -> List[str]:
    return [w.decide("life-open").exp_id for _ in range(k)]


class LiveWriter(Writer):
    """Continues the stored lifetime: new decisions of the open objective and the outcomes that mature meanwhile."""

    def __init__(self, lab: Lab, meta: Dict[str, Any], seed: int = 1):
        super().__init__(lab.store, lab.clock, seed=seed, horizons=meta.get("horizons", GOAL_HORIZONS))
        self.linker = lab.linker
        st = lab.store
        self.withheld = set(meta.get("withheld", []))
        for (e, body) in st._q("SELECT exp_id, body FROM queries WHERE resolved=0"):
            q = json.loads(body)
            if q["query_id"] in self.withheld:
                continue
            oid = e.split("_", 1)[1].rsplit("_", 1)[0]
            heapq.heappush(self.due, (q["issued_at"] + q["horizon_s"], q["query_id"], oid, q["goal_relevant"]))
        recs = st.iter_records(objective_id="life-open")
        self.k["life-open"] = len(recs)
        tops = [r for r in recs if not r.decision.chosen.parent_decision_id]
        self.last_top["life-open"] = tops[-1].decision.decision_id if tops else ""
        self.items = [f"item_life-open_{i}" for i in range(len(recs))][-8:]

    def advance(self, seconds: float) -> int:
        """Let time pass (no decisions): outcomes due in that window mature."""
        return self._mature(self.clock.now() + seconds)


def cocoa_pairs(tr: Any) -> int:
    """Number of (decision, later outcome) pairs HindsightProvider.credit evaluates for a whole matured unit
    (``_pairs`` on the full trajectory: its time and memory are proportional to this)."""
    n = 0
    for ev in tr.events:
        if ev.index < 0:
            continue
        for own, ts in enumerate(tr.times):
            if own == ev.index:
                continue
            if (own < ev.index and ts <= ev.observed_at) or (own > ev.index and ts < ev.observed_at):
                n += 1
    return n


def scenario(lab: Lab, meta: Dict[str, Any], T: Timer, *, quick: bool = False, closure: bool = True,
             memo_off_closed: bool = False, memo_off_open: bool = False, maturation: bool = True) -> Dict[str, Any]:
    """The routine learning path on a stored lifetime. Returns per-step plans for parity checks."""
    st, L, A = lab.store, lab.learner, lab.assigner
    info: Dict[str, Any] = {}
    n = st.count()
    T.run("refresh_eligibility.full(memo=%s)" % L.settings.eligibility_return_memo,
          lambda: L.refresh_eligibility(full=True))
    w = LiveWriter(lab, meta)
    # -- a new decision cycle: 4 decisions of the open objective while delayed outcomes of older segments mature
    for cycle in range(2):
        T.run("store.append(new decision)", lambda: _new_decisions(lab, w, 1))
        _new_decisions(lab, w, 3)
        w.advance(1800.0)
        plan = T.run("poll", lambda: L.poll())
        ids = plan.exp_ids if plan is not None else [e for e, in st._q(
            "SELECT exp_id FROM experiences ORDER BY seq DESC LIMIT 4")]
        info[f"cycle{cycle}_plan"] = len(ids)
        T.run("credit.assign(open: plan of %d records)" % len(ids), lambda: A.assign(ids, reason="scaling"),
              units=len(A.units.units_of(st.get_many(ids))))
        memo = L.settings.eligibility_return_memo
        if memo_off_open:
            L.settings.eligibility_return_memo = False
        T.run("refresh_eligibility.incremental(open plan, memo=%s)" % L.settings.eligibility_return_memo,
              lambda: L.refresh_eligibility(ids))
        L.settings.eligibility_return_memo = memo
        if cycle == 0:
            torch.manual_seed(5)
            T.run("learn.frequent_update(1 step)", lambda: L.learn(UpdatePlan(trigger="scaling", max_steps=1,
                                                                                 exp_ids=list(ids), budget_s=1e9)))
        st.pop_retrain(ids)
    # -- an outcome of the closed (unmatured) lifetime: its whole return is recomputed and re-credited
    closed_ids = _ids_of(st, "life-closed")
    q = next(qq for qq in st.pending_all() if "life-closed" in qq.query_id and qq.goal_relevant)
    if not quick:
        rest = [qq for qq in st.pending_all() if "life-closed" in qq.query_id and qq.goal_relevant]
        target = rest[0]
        lab.clock.advance(1.0)
        rep = lab.linker.reconcile(outcomes=[OutcomeObservation(
            query_id=target.query_id, status=OutcomeStatus.OBSERVED, value=0.7, observed_at=lab.clock.now(),
            verified=True, source="verifier", dedup_key=f"ev:{target.query_id}")])
        plan = L.poll()
        ids = plan.exp_ids if plan is not None else list(rep.retrain_marked)
        info["closed_plan"] = len(ids)
        T.run("credit.assign(closed lifetime of %d records)" % len(closed_ids),
              lambda: A.assign(ids, reason="scaling"), units=len(A.units.units_of(st.get_many(ids))))
        memo = L.settings.eligibility_return_memo
        if memo_off_closed:
            L.settings.eligibility_return_memo = False
        T.run("refresh_eligibility.incremental(closed lifetime, memo=%s)" % L.settings.eligibility_return_memo,
              lambda: L.refresh_eligibility(ids))
        L.settings.eligibility_return_memo = memo
        st.pop_retrain(ids)
    if not quick and maturation:
        # -- the closed lifetime matures (its last measurements arrive): credited and trained on as one unit
        lab.clock.advance(1.0)
        rest = [qq for qq in st.pending_all() if "life-closed" in qq.query_id and qq.goal_relevant]
        lab.linker.reconcile(outcomes=[OutcomeObservation(
            query_id=qq.query_id, status=OutcomeStatus.OBSERVED, value=0.5, observed_at=lab.clock.now(),
            verified=True, source="verifier", dedup_key=f"ev:{qq.query_id}") for qq in rest])
        plan = L.poll()
        ids = plan.exp_ids if plan is not None else closed_ids
        info["cocoa_pairs_matured_lifetime"] = cocoa_pairs(A.cocoa.returns.get("life-closed"))
        T.run("credit.assign(matured closed lifetime of %d records)" % len(closed_ids),
              lambda: A.assign(ids, reason="scaling"), cocoa_pairs=info["cocoa_pairs_matured_lifetime"])
        T.run("refresh_eligibility.incremental(matured closed lifetime)", lambda: L.refresh_eligibility(ids))
        torch.manual_seed(6)
        T.run("learn.frequent_update(matured lifetime in replay)",
              lambda: L.learn(UpdatePlan(trigger="scaling", max_steps=1, exp_ids=list(ids[-8:]), budget_s=1e9)))
        st.pop_retrain(ids)
    # -- objective closure of the open lifetime (CamLiveAgent.verified_outcome: every record re-queued)
    if closure and not quick:
        open_ids = _ids_of(st, "life-open")
        st.put_objective_outcome("life-open", status="achieved", value=1.0, evaluated_at=lab.clock.now(),
                                 verified=True, body={})
        st.mark_for_retraining(open_ids, "outcome_matured", outcome_key="objective:life-open", now=lab.clock.now())
        plan = T.run("poll(after closure: whole lifetime queued)", lambda: L.poll())
        ids = plan.exp_ids if plan is not None else open_ids
        T.run("credit.assign(closure: open lifetime of %d records)" % len(open_ids),
              lambda: A.assign(ids, reason="scaling"))
        T.run("refresh_eligibility.incremental(closure)", lambda: L.refresh_eligibility(ids))
        st.pop_retrain(ids)
    info["n_before"] = n
    return info


def micro(lab: Lab, T: Timer, *, n_rep: int = 3) -> None:
    """Store operations on their own."""
    st, L = lab.store, lab.learner
    rng = random.Random(3)
    ids = [e for e, in st._q("SELECT exp_id FROM experiences ORDER BY seq")]
    T.run("store.trajectory(life-open)", lambda: len(st.trajectory("life-open")), repeat=n_rep)
    T.run("store.trajectory(life-closed)", lambda: len(st.trajectory("life-closed")), repeat=n_rep)
    T.run("store.trajectory(past-0000, 100 records)", lambda: len(st.trajectory("past-0000")), repeat=n_rep)
    T.run("store.iter_records(all)", lambda: len(st.iter_records()), repeat=1)
    s100, s1000 = rng.sample(ids, min(100, len(ids))), rng.sample(ids, min(1000, len(ids)))
    T.run("store.get_many(100)", lambda: len(st.get_many(s100)), repeat=n_rep)
    T.run("store.get_many(1000)", lambda: len(st.get_many(s1000)), repeat=n_rep)
    T.run("store.get(1)", lambda: st.get(s100[0]) is not None, repeat=n_rep)
    for loss in ("world", "rudder"):
        st._gen += 1                                   # as after any write
        T.run(f"store.sample_ids(16, {loss}) after a write", lambda: len(st.sample_ids(16, loss=loss)))
        T.run(f"store.sample_ids(16, {loss}) cached index", lambda: len(st.sample_ids(16, loss=loss)), repeat=n_rep)
    provs = [p for p in L.providers if getattr(p, "uses_batch", True)]
    st._gen += 1
    T.run("learner._sample(12 providers, 16) after a write", lambda: len(L._sample(provs, 16, s100[:8])[0]))
    T.run("store.count(loss=world)", lambda: st.count(loss="world"), repeat=n_rep)
    T.run("store.mark_for_retraining(100)", lambda: st.mark_for_retraining(s100, "outcome_matured", now=1.0))
    T.run("store.retrain_queue() (100 queued)", lambda: len(st.retrain_queue()), repeat=n_rep)
    T.run("store.pop_retrain(100)", lambda: st.pop_retrain(s100))
    T.run("store.mark_for_retraining(all)", lambda: st.mark_for_retraining(ids, "return_changed", now=2.0))
    T.run("store.retrain_queue() (all queued)", lambda: len(st.retrain_queue()), repeat=n_rep)
    T.run("store.pop_retrain(all)", lambda: st.pop_retrain(ids))
    recs = st.get_many(s100[:20])

    def credits():
        for i, r in enumerate(recs):
            st.set_credits(r.exp_id, {"simple": (0.1 * i, 0.01), "rudder": (0.2, 0.1), "cocoa": (0.3 + i, 0.2)},
                           version=99, reason="micro", ts=1.0)
        return len(recs)
    T.run("store.set_credits x20", credits)

    def updates():
        for r in recs:
            r.eligible["micro"] = not r.eligible.get("micro", False)
            st.update(r)
        return len(recs)
    T.run("store.update(eligibility flag) x20", updates)
    T.run("store.position_in_objective x100", lambda: sum(
        st.position_in_objective("life-open", int(r.seq)) for r in st.get_many(s100)))
    T.run("store.objective_ids()", lambda: len(st.objective_ids()), repeat=n_rep)
    T.run("store.pending(now)", lambda: len(st.pending(lab.clock.now())), repeat=1)
    pend = [q for q in st.pending_all() if q.goal_relevant][:5]
    it = iter(pend)

    def one_outcome():
        q = next(it)
        lab.clock.advance(1.0)
        return lab.linker.reconcile(outcomes=[OutcomeObservation(
            query_id=q.query_id, status=OutcomeStatus.OBSERVED, value=0.3, observed_at=lab.clock.now(), verified=True,
            source="verifier", dedup_key=f"ev:{q.query_id}")]).outcomes_accepted
    if pend:
        T.run("linker.reconcile(1 outcome: add_outcome + link + queue 64 predecessors)", one_outcome,
              repeat=len(pend))


def cmd_measure(a: argparse.Namespace) -> int:
    torch.set_num_threads(a.threads)
    meta = json.load(open(a.store + ".meta.json"))
    work = os.path.join(a.work, f"run_{os.getpid()}")
    os.makedirs(work, exist_ok=True)
    path = os.path.join(work, "store.sqlite")
    shutil.copy(a.store, path)
    try:
        settings, store_kw, credit_kw = _switches(a.switch)
        t0 = time.process_time()
        lab = build_lab(path, settings=settings, store_kw=store_kw, credit_kw=credit_kw,
                        now=meta["now"])
        T = Timer(lab, mem=a.mem)
        T.rows.append({"op": "learner construction (segment split: every stored objective read)",
                       "i": 0, "cpu": round(time.process_time() - t0, 6), "s": None, "counts": {}})
        db = decode_breakdown(lab.store)
        print(json.dumps({"decode": db}), flush=True)
        info = scenario(lab, meta, T, quick=a.quick, closure=not a.no_closure, memo_off_closed=a.memo_off_closed,
                        memo_off_open=a.memo_off_open, maturation=not a.no_maturation)
        micro(lab, T)
        import resource
        out = {"meta": meta, "switches": a.switch, "decode": db, "rows": T.rows, "info": info,
               "threads": a.threads, "mem": a.mem, "decode_cache": lab.store.decode_cache_stats(),
               "units": dict(lab.assigner.units.stats), "maxrss_mb": resource.getrusage(
                   resource.RUSAGE_SELF).ru_maxrss / 1024}
        if a.out:
            with open(a.out, "w") as fh:
                json.dump(out, fh, indent=1, default=str)
        lab.store.close()
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return 0


def _switches(sw: Sequence[str]) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    settings: Dict[str, Any] = {}
    store_kw: Dict[str, Any] = {}
    credit_kw: Dict[str, Any] = {}
    for s in sw or ():
        k, v = s.split("=", 1)
        val: Any = json.loads(v) if v not in ("true", "false") else v == "true"
        if k.startswith("store."):
            store_kw[k[6:]] = val
        elif k.startswith("credit."):
            credit_kw[k[7:]] = val
        else:
            settings[k] = val
    return settings, store_kw, credit_kw


def dump_state(st: SqliteExperienceStore) -> Dict[str, Any]:
    """Everything the learning path writes, for parity: records (every field), eligibility, credit history, queue."""
    recs = {r.exp_id: r.to_dict() for r in st.iter_records()}
    elig = st._q("SELECT loss, exp_id, flag FROM eligibility ORDER BY loss, exp_id")
    hist = st._q("SELECT exp_id, estimator, version, value, uncertainty, reason FROM credit_history ORDER BY "
                 "exp_id, estimator, version")
    rows = st._q("SELECT exp_id, success, delayed, n_pending, n_outcomes, surprise, credit_mag, static_sha, "
                 "result_sha, dyn_sha FROM experiences ORDER BY seq")
    q = st._q("SELECT exp_id, reason, outcome_key FROM retrain_queue ORDER BY exp_id, reason, outcome_key")
    return {"records": recs, "eligibility": elig, "credit_history": hist, "index": rows, "queue": q}


def prime(path: str, meta: Dict[str, Any], **lab_kw: Any) -> Dict[str, Any]:
    """Steady state of a live store: every record carries its eligibility flags and the credit of every estimator
    that has one for it (one full refresh and one assignment over every unit, by the model the measurements use)."""
    lab = build_lab(path, now=meta["now"], **lab_kw)
    t0 = time.perf_counter()
    r = lab.learner.refresh_eligibility(full=True)
    t1 = time.perf_counter()
    up = lab.assigner.assign(reason="prime")
    t2 = time.perf_counter()
    lab.store.flush()
    lab.store.close()
    return {"prime_refresh_s": t1 - t0, "prime_assign_s": t2 - t1, "prime_refresh": r,
            "prime_matured_units": len(up.matured), "prime_units": len(up.objectives),
            "prime_written": up.written}


def cmd_build(a: argparse.Namespace) -> int:
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "store.sqlite")
    # the exact store switches only make building faster (the same content: tests/credit/test_accel_scaling.py); the
    # lookup indexes they create are dropped again, so the reference measurements see the reference schema
    kw = dict(decode_cache_mb=1024, fast_update=True, lookup_indexes=True) if a.fast else {}
    meta = build(path, a.n, seed=a.seed, pad=a.pad, store_kw=kw)
    if not a.no_prime:
        meta.update(prime(path, meta, store_kw=kw))
    if a.fast:
        st = SqliteExperienceStore(path, durable=False)
        st._db.executescript("DROP INDEX IF EXISTS eligibility_exp; DROP INDEX IF EXISTS outcomes_query;")
        st.flush()
        st.close()
        meta["bytes"] = os.path.getsize(path)
        with open(path + ".meta.json", "w") as fh:
            json.dump(meta, fh)
    print(json.dumps({k: v for k, v in meta.items() if k != "withheld"}))
    return 0


def cmd_payload(a: argparse.Namespace) -> int:
    """Per-record decode / update cost against the size of a record (``--pad`` characters of rationale on each of
    the 5 candidates; parts above 64 kB are stored as zlib blobs, as in the store's default configuration)."""
    from cam_live.credit.replay import _COLS
    out = []
    for pad in a.pads:
        d = os.path.join(a.work, f"payload_{os.getpid()}_{pad}")
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, "store.sqlite")
        try:
            st = SqliteExperienceStore(path, durable=False)
            w = Writer(st, SimClock(T0), seed=0, pad=pad)
            with st.batch():
                w.objective("obj", a.n, "open")
            st.close()
            row: Dict[str, Any] = {"pad": pad}
            for name, kw in (("reference", {}), ("decode_cache", {"decode_cache_mb": 4096}),
                             ("fast_update", {"fast_update": True}),
                             ("both", {"decode_cache_mb": 4096, "fast_update": True})):
                st = SqliteExperienceStore(path, durable=False, **kw)
                if name == "reference":
                    row["decode"] = decode_breakdown(st, n=a.n)
                rows = st._q(f"SELECT {_COLS} FROM experiences ORDER BY seq")
                k = len(rows)
                gc.collect()
                c0 = time.process_time()
                recs = [st._row(r) for r in rows]
                c1 = time.process_time()
                reads = []
                for _ in range(3):
                    gc.collect()
                    t = time.process_time()
                    recs = [st._row(r) for r in rows]
                    reads.append(time.process_time() - t)
                gc.collect()
                c2 = time.process_time()
                for r in recs:
                    r.eligible["x"] = not r.eligible.get("x", False)
                    st.update(r)
                c3 = time.process_time()
                v = len(out) * 10 + len(row)
                for i, r in enumerate(recs):
                    st.set_credits(r.exp_id, {"simple": (0.5 + i + v, 0.1), "cocoa": (0.25 * i + v, None)},
                                   version=v)
                c4 = time.process_time()
                row[name] = {"read1_ms": 1e3 * (c1 - c0) / k, "read2_ms": 1e3 * min(reads) / k,
                             "update_ms": 1e3 * (c3 - c2) / k, "set_credits_ms": 1e3 * (c4 - c3) / k,
                             "cache": st.decode_cache_stats()}
                st.close()
            print(json.dumps(row), flush=True)
            out.append(row)
        finally:
            shutil.rmtree(d, ignore_errors=True)
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(out, fh, indent=1)
    return 0


def _op_key(op: str) -> str:
    """Operation names without the sizes they carry ("plan of 217 records" -> "plan")."""
    import re
    return re.sub(r" of \d+ records", "", re.sub(r"plan of \d+ records", "plan", op))


def cmd_report(a: argparse.Namespace) -> int:
    """Markdown table: operation x store size, CPU seconds of the reference and with the switches (min over repeats
    and cycles), records decoded, speed-up."""
    cols = []
    for spec in a.results:
        label, ref, acc = spec.split(":")
        cols.append((label, json.load(open(ref)), json.load(open(acc)) if acc else None))

    def table(d: Dict[str, Any]) -> Dict[str, Tuple[float, Any]]:
        out: Dict[str, Tuple[float, Any]] = {}
        for r in d["rows"]:
            k = _op_key(r["op"])
            cpu = r.get("cpu") if r.get("cpu") is not None else r.get("s")
            rows = (r.get("counts") or {}).get("rows")
            if k not in out or cpu < out[k][0]:
                out[k] = (cpu, rows)
        return out
    tabs = [(label, table(ref), table(acc) if acc else {}) for label, ref, acc in cols]
    ops: List[str] = []
    for _, ref, acc in tabs:
        for k in list(ref) + list(acc):
            if k not in ops:
                ops.append(k)
    head = "| operation | " + " | ".join(f"{l} reference | {l} switched" for l, _, _ in tabs) + " |"
    print(head)
    print("|" + "---|" * (1 + 2 * len(tabs)))

    def cell(v: Optional[Tuple[float, Any]]) -> str:
        if v is None:
            return "-"
        return f"{v[0]:.3g} s" + (f" ({v[1]} dec)" if v[1] else "")
    for k in ops:
        cells = []
        for _, ref, acc in tabs:
            r, s_ = ref.get(k), acc.get(k)
            x = f" **{r[0] / s_[0]:.1f}x**" if (r and s_ and s_[0] > 0 and r[0] / s_[0] >= 1.5) else ""
            cells += [cell(r), cell(s_) + x]
        print(f"| {k} | " + " | ".join(cells) + " |")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--n", type=int, required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--pad", type=int, default=0)
    b.add_argument("--threads", type=int, default=4)
    b.add_argument("--no-prime", action="store_true")
    b.add_argument("--fast", action="store_true")
    m = sub.add_parser("measure")
    m.add_argument("--store", required=True)
    m.add_argument("--work", default=os.environ.get("TMPDIR", "/tmp"))
    m.add_argument("--out", default="")
    m.add_argument("--switch", action="append", default=[])
    m.add_argument("--threads", type=int, default=4)
    m.add_argument("--mem", action="store_true")
    m.add_argument("--quick", action="store_true")
    m.add_argument("--no-closure", action="store_true")
    m.add_argument("--memo-off-closed", action="store_true")
    m.add_argument("--memo-off-open", action="store_true")
    m.add_argument("--no-maturation", action="store_true")
    pl = sub.add_parser("payload")
    pl.add_argument("--pads", type=int, nargs="+", default=[0, 4000, 20000, 100000])
    pl.add_argument("--n", type=int, default=150)
    pl.add_argument("--work", default=os.environ.get("TMPDIR", "/tmp"))
    pl.add_argument("--out", default="")
    rp = sub.add_parser("report")
    rp.add_argument("results", nargs="+", help="label:reference.json:switched.json")
    a = ap.parse_args()
    return {"build": cmd_build, "measure": cmd_measure, "payload": cmd_payload, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
