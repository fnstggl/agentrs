"""ACCEL scaling (docs/ACCELERATION.md section 8): the exact store / learner accelerations behind switches give the
reference computation's results - every stored byte, every returned record (types included), every raised error,
every eligibility flag, credit value and parameter - after new experiences, delayed and out-of-order outcomes,
objective closure, parameter updates and checkpoint restoration.

* store ``decode_cache_mb``: decoded record parts cached under the stored part itself, fresh objects on every read;
* store ``fast_update``: ``update`` decodes the stored record once and serialises the new one once;
* store ``lookup_indexes``: eligibility flags indexed by record and outcomes by query (no whole-table scan per write);
* store ``shared_sample_index``: one read of the stratum per store generation for every loss's sampling index;
* credit ``incremental_units``: segment / top-level index of a lifetime maintained from record identities, segment
  records read by id;
* credit ``share_encoder``: RUDDER and COCOA encode a unit's trajectory once per model version.
"""
import math
import os
import shutil

import pytest
import torch

from cam_live.contracts import OutcomeObservation, OutcomeStatus, ResultStatus
from cam_live.credit.replay import ImmutableHistoryError, OutcomeTimingError, SqliteExperienceStore

SWITCHED = dict(decode_cache_mb=64, fast_update=True, lookup_indexes=True, shared_sample_index=True)


# ---------------------------------------------------------------------------------------------------- helpers
def same(a, b, path="$"):
    """Exact equality: the same types all the way down, floats bit for bit (nan == nan, -0.0 != 0.0)."""
    assert type(a) is type(b), (path, type(a), type(b))
    if isinstance(a, float):
        assert (math.isnan(a) and math.isnan(b)) or (a == b and math.copysign(1, a) == math.copysign(1, b)), \
            (path, a, b)
    elif isinstance(a, dict):
        assert list(a) == list(b), (path, list(a), list(b))
        for k in a:
            same(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), (path, len(a), len(b))
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{path}[{i}]")
    elif hasattr(a, "__dataclass_fields__"):
        for k in a.__dataclass_fields__:
            same(getattr(a, k), getattr(b, k), f"{path}.{k}")
    else:
        assert a == b, (path, a, b)


def db_dump(st):
    """Every row of every table the learning path writes (bodies, hashes, index columns, flags, history, queue)."""
    out = {}
    for t in ("experiences", "eligibility", "queries", "outcomes", "links", "retrain_queue", "credit_ledger",
              "objective_outcomes", "credit_history", "versions", "items"):
        cols = [r[1] for r in st._q(f"PRAGMA table_info({t})")]
        if t == "links":
            cols = [c for c in cols if c not in ("link_id", "body")]      # random ids (new_id); bodies carry them
        out[t] = sorted(st._q(f"SELECT {', '.join(cols)} FROM {t}"), key=repr)
    out["kv"] = sorted(st._q("SELECT key, value FROM meta WHERE key LIKE 'kv:%'"))
    return out


def outcome(rec, value, at, **kw):
    q = rec.pending_queries[0]
    return OutcomeObservation(query_id=q.query_id, status=OutcomeStatus.OBSERVED, value=value, observed_at=at, **kw)


def twins(tmp_path, build, **switched):
    """The same store content twice: the reference and one with the switches."""
    a = tmp_path / "ref"
    b = tmp_path / "acc"
    a.mkdir()
    st = SqliteExperienceStore(str(a / "s.sqlite"), durable=False)
    build(st)
    st.close()
    shutil.copytree(a, b)
    os.remove(b / "s.sqlite.lock")
    return (SqliteExperienceStore(str(a / "s.sqlite"), durable=False),
            SqliteExperienceStore(str(b / "s.sqlite"), durable=False, **(switched or SWITCHED)))


def both(stores, fn):
    """Run ``fn`` on both stores; results (or the raised error: type and message) must be identical."""
    res = []
    for st in stores:
        try:
            res.append(("ok", fn(st)))
        except Exception as e:  # noqa: BLE001
            res.append(("err", type(e), str(e)))
    if res[0][0] == "ok" and res[1][0] == "ok":
        same(res[0][1], res[1][1])
    else:
        assert res[0] == res[1], res
    return res[0]


# ---------------------------------------------------------------------------------------------------- store level
def test_decode_cache_and_fast_update_store_and_return_exactly_what_the_reference_does(tmp_path, make_record):
    """Reads, updates, credit writes, outcomes (delayed, duplicate, verified upgrade, misdated), refused history
    rewrites, an allowed static change (a new decision annotation), blobs and a reopened store (checkpoint
    restoration: the cache starts empty) - identical returns, errors and stored rows; returned records are
    independent of the cache (mutating them changes nothing that is read later)."""
    def build(st):
        for i in range(12):
            rec = make_record(i, objective="o1" if i < 8 else "o2", text_pad=30000 if i % 5 == 0 else 0)
            st.append(rec)

    ref, acc = twins(tmp_path, build)
    for st in (ref, acc):
        st.blob_threshold = 16 * 1024               # some parts are blobs (zlib, content address)
    stores = (ref, acc)
    ids = [f"e{i}" for i in range(12)]
    for _ in range(2):                              # second pass: cache hits
        both(stores, lambda st: st.get_many(ids[::-1]))
        both(stores, lambda st: st.trajectory("o1"))
        both(stores, lambda st: st.iter_records(since_seq=3, provenance="live"))
    # a returned record may be mutated by its caller: the next read is unaffected
    for st in stores:
        r = st.get("e1")
        r.decision.candidates[0].action.arguments["choice"] = 99
        r.outcomes.append(outcome(r, 5.0, 1.0))
        r.eligible["poison"] = True
    both(stores, lambda st: st.get("e1"))

    def upd(st, i, **change):
        r = st.get(ids[i])
        for k, v in change.items():
            if k == "eligible":
                r.eligible.update(v)
            elif k == "annotate":
                r.decision.diagnostics.update(v)
            elif k == "outcome":
                r.outcomes.append(outcome(r, *v))
            elif k == "credit":
                r.credit.update(v)
            elif k == "rewrite":
                v(r)
        st.update(r)
        return st.get(ids[i])

    for i in range(12):
        both(stores, lambda st: upd(st, i, eligible={"world": i % 2 == 0, "val:world": i % 3 == 0}))
    both(stores, lambda st: upd(st, 2, annotate={"trace": {"n": 3}}))                 # static part changes
    both(stores, lambda st: upd(st, 5, annotate={"trace": {"n": 4}}))                 # ... a blob part too
    both(stores, lambda st: upd(st, 3, outcome=(2.0, 1200.0)))                         # a delayed outcome
    both(stores, lambda st: upd(st, 4, outcome=(2.0, 900.0)))                          # before its decision
    both(stores, lambda st: upd(st, 5, rewrite=lambda r: setattr(r.decision, "ts", 5.0)))
    both(stores, lambda st: upd(st, 5, rewrite=lambda r: setattr(r.result, "status", ResultStatus.FAILED)))
    both(stores, lambda st: upd(st, 6, annotate={"arm": "treatment"}))                 # protected annotation
    both(stores, lambda st: upd(st, 0, credit={"simple": float("nan")}))               # odd values round-trip
    both(stores, lambda st: upd(st, 0, credit={"simple": -0.0, "cocoa": 1e-300}))
    for i in range(12):
        both(stores, lambda st: st.set_credits(ids[i], {"simple": (0.1 * i, 0.01), "cocoa": (i * 1.5, None),
                                                        "rudder": None}, version=3, reason="t", ts=7.0))
    for i in (1, 7, 9):                             # outcomes through add_outcome: matured late, repeated, upgraded
        both(stores, lambda st: st.add_outcome(outcome(st.get(ids[i]), 1.0 + i, 5000.0 + i)))
        both(stores, lambda st: st.add_outcome(outcome(st.get(ids[i]), 3.0, 6000.0)))
        both(stores, lambda st: st.add_outcome(outcome(st.get(ids[i]), 4.0, 6100.0, verified=True)))
    both(stores, lambda st: st.set_eligible(ids, "rudder", False))

    def sample(st):                                 # sampling indices after writes, and inside a transaction
        out = [st.sample_ids(5, loss=l) for l in ("world", "rudder", "*", "cocoa", "world")]
        out.append(st.sample_ids(4, loss="world", seed=3, strata={"recent": 1.0, "failure": 1.0}))
        with st.batch():
            st.set_eligible(ids[:6], "world", False)
            out.append(st.sample_ids(6, loss="world"))
            st.set_eligible(ids[:3], "world", True)
            out.append(st.sample_ids(6, loss="world"))
        out.append(st.sample_ids(6, loss="world"))
        out.append(st.last_sample_info)
        return out
    both(stores, sample)
    both(stores, lambda st: st.refresh_eligibility("world", lambda r: r.seq % 2 == 1))
    both(stores, lambda st: st.put_objective_outcome("o1", status="achieved", value=1.0, verified=True))
    both(stores, lambda st: st.get_many(ids))
    same(db_dump(ref), db_dump(acc))
    assert acc.decode_cache_stats()["hits"] > 0
    assert sum(1 for (b,) in acc._q("SELECT static_body FROM experiences") if b.startswith("blob:")) >= 3
    assert ref.stats == acc.stats
    # checkpoint restoration: the store is reopened (an empty cache), the lifetime continues
    paths = [st.path for st in stores]
    for st in stores:
        st.close()
    stores = (SqliteExperienceStore(paths[0], durable=False),
              SqliteExperienceStore(paths[1], durable=False, **SWITCHED))
    both(stores, lambda st: st.append(make_record(20, objective="o2")))
    both(stores, lambda st: st.add_outcome(outcome(st.get("e20"), 2.5, 9999.0)))
    both(stores, lambda st: upd(st, 8, eligible={"cocoa": True}))
    both(stores, lambda st: st.iter_records())
    same(db_dump(stores[0]), db_dump(stores[1]))
    for st in stores:
        st.close()


def test_fast_update_raises_the_same_history_errors(tmp_path, make_record):
    """Every refused rewrite of test_replay's history test: the same error type and message (problem list)."""
    def build(st):
        st.append(make_record(0))
        st.append(make_record(1, provenance="staging"))

    stores = twins(tmp_path, build, fast_update=True)
    rewrites = [
        lambda r: setattr(r.decision, "probabilities", [0.9, 0.05, 0.05]),
        lambda r: setattr(r.decision, "ts", 5.0),
        lambda r: r.context_item_refs.append("late"),
        lambda r: setattr(r, "provenance", "staging"),
        lambda r: setattr(r.decision, "chosen_index", 2),
        lambda r: setattr(r, "goal_text", "another goal"),
        lambda r: r.decision.diagnostics.update(arm="treatment"),
        lambda r: setattr(r.result, "status", ResultStatus.FAILED),
        lambda r: setattr(r.pending_queries[0], "horizon_s", 1.0),
        lambda r: setattr(r, "pending_queries", []),
        lambda r: setattr(r, "seq", 99),
        lambda r: setattr(r, "lifetime", 3),
        lambda r: setattr(r, "duration_s", 1.0),
        lambda r: (r.outcomes.append(outcome(r, 2.0, 1200.0)), setattr(r.result, "retries", 2)),
    ]
    for change in rewrites:
        def go(st, change=change):
            r = st.get("e0")
            change(r)
            st.update(r)
        res = both(stores, go)
        assert res[0] == "err" and res[1] in (ImmutableHistoryError, OutcomeTimingError), res
    same(db_dump(stores[0]), db_dump(stores[1]))
    assert stores[0].stats == stores[1].stats


# ---------------------------------------------------------------------------------------------------- learning path
SCRIPTS = os.path.join(os.path.dirname(__file__), "..", "..", "scripts")

ALL_SWITCHES = {"store": dict(decode_cache_mb=64, fast_update=True, shared_sample_index=True, lookup_indexes=True),
                "credit": dict(share_encoder=True, incremental_units=True)}


class _Record:
    """Stands in for the benchmark's timer: runs each step and keeps what it returned."""

    def __init__(self):
        self.out = []

    def run(self, name, fn, **_):
        res = fn()
        self.out.append((name, res))
        return res


def _summary(x):
    """What a learning-path step returned, without the random ids (update ids, link ids) and wall times."""
    import dataclasses
    from cam_live.learning_api import UpdatePlan
    from cam_live.contracts import LearningUpdateRecord
    if isinstance(x, UpdatePlan):
        return ("plan", x.trigger, list(x.exp_ids), x.max_steps)
    if isinstance(x, list) and x and isinstance(x[0], LearningUpdateRecord):
        return [("upd", u.timescale, u.losses, u.exp_ids, u.grad_norms, u.weight_delta, u.param_groups,
                 u.credit_changes) for u in x]
    if dataclasses.is_dataclass(x):
        return {k: v for k, v in dataclasses.asdict(x).items() if k not in ("ts",)}
    return x


def _run_lifetime(path, meta, *, store_kw, credit_kw, restore_dir=None):
    import sys
    sys.path.insert(0, os.path.abspath(SCRIPTS))
    import accel_scaling as S
    lab = S.build_lab(path, store_kw=store_kw, credit_kw=credit_kw, now=meta["now"])
    rec = _Record()
    S.scenario(lab, meta, rec)                     # new decisions, delayed outcomes, learning, closure, maturation
    # checkpoint restoration: weights, learner and credit state into a new process-equivalent (store reopened)
    state = {"model": {k: v.clone() for k, v in lab.model.state_dict().items()},
             "learner": lab.learner.state_dict(), "credit": lab.assigner.state_dict(),
             "sampler": lab.store.state_dict(), "now": lab.clock.now()}
    lab.store.close()
    lab = S.build_lab(path, store_kw=store_kw, credit_kw=credit_kw, now=state["now"])
    lab.model.load_state_dict(state["model"])
    lab.learner.load_state_dict(state["learner"])
    lab.assigner.load_state_dict(state["credit"])
    lab.store.load_state_dict(state["sampler"])
    w = S.LiveWriter(lab, dict(meta, withheld=[]))
    for _ in range(3):                              # the lifetime goes on after the restart
        S._new_decisions(lab, w, 2)
        w.advance(3600.0)
        plan = rec.run("poll", lab.learner.poll)
        ids = plan.exp_ids if plan is not None else []
        rec.run("assign", lambda: lab.assigner.assign(ids, reason="restored"))
        rec.run("refresh", lambda: lab.learner.refresh_eligibility(ids))
        torch.manual_seed(9)
        rec.run("learn", lambda: lab.learner.learn(
            dataclasses_replace_plan(ids)))
        lab.store.pop_retrain(ids)
    stats = {"cache": lab.store.decode_cache_stats(), "units": dict(lab.assigner.units.stats),
             "shared_encoder": lab.assigner.shared_encoder,
             "base_index": bool(lab.store._base_cache)}
    out = {"stats": stats, "steps": [(n, _summary(r)) for n, r in rec.out],
           "params": {k: v.detach().clone() for k, v in lab.model.state_dict().items()},
           "db": db_dump(lab.store), "records": {r.exp_id: r for r in lab.store.iter_records()},
           "learner": lab.learner.state_dict()}
    lab.store.close()
    return out


def dataclasses_replace_plan(ids):
    from cam_live.learning_api import UpdatePlan
    return UpdatePlan(trigger="restored", max_steps=2, exp_ids=list(ids), budget_s=1e9)


def test_the_learning_path_with_every_scaling_switch_matches_the_reference(tmp_path):
    """A stored lifetime (closed matured objectives, a closed unmatured one, an open one in segments; delayed,
    out-of-order outcomes, sub-decisions) on the agent's credit wiring (own encoders for RUDDER and COCOA, segment
    units, the segment split): new decisions, outcomes, poll, credit assignment, eligibility refresh (incremental
    and full), frequent updates (parameter updates), closure of the open lifetime, maturation of the closed one,
    then a checkpoint restoration into a fresh learner on the reopened store and more of the lifetime. Every step's
    result, every stored row, every record and every parameter is identical with the switches on."""
    import sys
    sys.path.insert(0, os.path.abspath(SCRIPTS))
    import accel_scaling as S
    torch.set_num_threads(1)
    base = tmp_path / "base"
    base.mkdir()
    meta = S.build(str(base / "store.sqlite"), 200, seed=1, horizons=(120.0, 600.0, 1800.0, 5400.0))
    meta.update(S.prime(str(base / "store.sqlite"), meta))
    runs = {}
    for name, sw in (("reference", {"store": {}, "credit": {}}), ("switched", ALL_SWITCHES)):
        d = tmp_path / name
        shutil.copytree(base, d)
        os.remove(d / "store.sqlite.lock")
        torch.manual_seed(0)
        runs[name] = _run_lifetime(str(d / "store.sqlite"), meta, store_kw=sw["store"], credit_kw=sw["credit"])
    a, b = runs["reference"], runs["switched"]
    assert [n for n, _ in a["steps"]] == [n for n, _ in b["steps"]]
    for (n, x), (_, y) in zip(a["steps"], b["steps"]):
        same(x, y, n)
    for k in a["params"]:
        assert torch.equal(a["params"][k], b["params"][k]), k
    same(a["db"], b["db"])
    assert list(a["records"]) == list(b["records"])
    for e in a["records"]:
        same(a["records"][e], b["records"][e], e)
    same(a["learner"], b["learner"])
    # the switches were at work, and the scenario exercised what it claims to
    st = b["stats"]
    assert st["cache"]["hits"] > 0 and st["units"]["light_syncs"] > 0 and st["shared_encoder"] and st["base_index"], st
    assert not a["stats"]["shared_encoder"] and a["stats"]["units"]["light_syncs"] == 0
    names = [n for n, _ in a["steps"]]
    assert any("matured closed lifetime" in n for n in names) and any("closure" in n for n in names)
    assert sum(1 for n, x in a["steps"] if n.startswith("credit.assign") and x["matured"]) >= 2


def test_the_scaling_switches_are_off_by_default(tmp_path):
    """Research switches: nothing changes for a store, assigner or agent that does not ask for them."""
    import inspect
    from cam_live.credit.providers import CreditAssigner
    from cam_live.credit.segments import CreditUnits
    sig = inspect.signature(SqliteExperienceStore.__init__).parameters
    assert sig["decode_cache_mb"].default == 0.0 and sig["fast_update"].default is False
    assert sig["lookup_indexes"].default is False and sig["shared_sample_index"].default is False
    sig = inspect.signature(CreditAssigner.__init__).parameters
    assert sig["share_encoder"].default is False and sig["incremental_units"].default is False
    assert inspect.signature(CreditUnits.__init__).parameters["incremental"].default is False
    st = SqliteExperienceStore(str(tmp_path / "s.sqlite"), durable=False)
    assert st._parts_cache is None and not st.fast_update and not st.shared_sample_index
    assert not [n for (n,) in st._q("SELECT name FROM sqlite_master WHERE name IN ('eligibility_exp', 'outcomes_query')")]
    st.close()
    import os as _os
    root = _os.path.join(_os.path.dirname(__file__), "..", "..", "configs")
    for name in sorted(_os.listdir(root)):
        if name.startswith("cam_live") and name.endswith(".yaml"):
            text = open(_os.path.join(root, name)).read()
            assert "share_trajectory_encoder" not in text and "incremental_units" not in text, name


def test_the_agent_applies_the_configured_scaling_switches(tmp_path):
    """``credit.store`` reaches the agent's experience store, ``credit.share_trajectory_encoder`` and
    ``credit.incremental_units`` its credit assigner; an unknown store option is refused."""
    from cam_live.agent import CamLiveAgent
    from cam_live.contracts import SimClock
    from int_helpers import agent_config
    cfg = agent_config(0, use_backbone=False, planner=False)
    cfg.sections["credit"].update(store=dict(decode_cache_mb=32, fast_update=True, lookup_indexes=True,
                                             shared_sample_index=True),
                                  share_trajectory_encoder=True, incremental_units=True)
    a = CamLiveAgent(cfg, str(tmp_path / "run"), clock=SimClock())
    st = a.store
    assert st._parts_cache is not None and st.fast_update and st.shared_sample_index
    assert len(st._q("SELECT name FROM sqlite_master WHERE name IN ('eligibility_exp', 'outcomes_query')")) == 2
    assert a.assigner.shared_encoder and a.rudder.encoder is a.cocoa.encoder and a.assigner.units.incremental
    st.close()
    cfg = agent_config(0, use_backbone=False, planner=False)
    a = CamLiveAgent(cfg, str(tmp_path / "ref"), clock=SimClock())
    assert a.store._parts_cache is None and not a.assigner.shared_encoder and not a.assigner.units.incremental
    a.store.close()
    cfg.sections["credit"]["store"] = {"decode_cache": 1}
    with pytest.raises(KeyError):
        CamLiveAgent(cfg, str(tmp_path / "bad"), clock=SimClock())
