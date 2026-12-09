"""Stream units through the v5 harness (docs/CONTINUAL_PROTOCOL.md 1, 7, 10, 11) on tiny Family A streams:

* accounting: lifetime = prior + sum of incremental phase totals (inheriting conditions), lifetime = the phase's own
  incremental (fresh), stream total = sum of phase incrementals, prior experience carried with the weights;
* transfer operators: continual keeps the same knowledge state across the boundary, fresh restores the recorded
  initial state, weight_only carries the weights with a fresh optimiser, permuted scrambles every leaf;
* determinism: every condition's phase 1 is bit-identical;
* isolation: a spy learner on the object path receives only numeric arrays (no string anywhere), no capability /
  family / phase label is in any learner checkpoint, the ledger world ids are opaque;
* evaluation: knowledge state unchanged, chance controls cached, the chain-success metric on synthetic provenance;
* records: the stream and summary run records validate and fill G03 / G04 / G06 / G07 in the Observatory.
"""
import json
import re

import numpy as np
import pytest

from crucible6.continual import analysis as AN
from crucible6.continual import capability as CAP
from crucible6.continual import runner as RN
from crucible6.continual import spec as SP
from crucible6.continual import transfer as TR

HP = dict(n_steps=8, n_minibatches=2, update_epochs=2, hidden=16, conv_channels=4, vec_hidden=8)
EXP = "cl-test"
CAPS = ("A-intake", "A-mixing")
LABELS = [c.encode() for c in SP.FAMILY_A + SP.FAMILY_C] + [b"thermal", b"ignition", b"catalysis", b"mixheat"]


def _spec(rep=0, budget=400, **kw):
    base = dict(n_train_worlds=3, n_acq_worlds=3, n_ret_worlds=2, episodes=1, n_world_slots=2, eval_ticks=16,
                within_budgets=(100,))
    base.update(kw)
    return SP.StreamSpec(EXP, rep, CAPS, budget=budget, **base)


@pytest.fixture(scope="module")
def experiment(tmp_path_factory):
    root = tmp_path_factory.mktemp("cl")
    spec = _spec()
    units = {}
    for cond in ("continual", "fresh", "weight_only", "permuted"):
        r = RN.StreamRunner(spec, cond, 0, "ppo", root, hp_overrides=HP, keep="all", log=lambda *a: None)
        units[cond] = r.run()
    summary = AN.analyse(root, EXP, n_boot=100)
    return root, spec, units, summary


def _blob(path):
    from pathlib import Path
    return Path(path).read_bytes()


def _phase_ckpts(root, spec, cond, k):
    from crucible6.telemetry import read_run_record
    recs = read_run_record(root / spec.stream_id / f"{cond}-s0" / f"p{k}" / "run_record.jsonl")
    return [r for r in recs if r["record_type"] == "checkpoint"]


def _learner(spec, root, path):
    cfg = RN.StreamWorlds(spec, root).pool(spec.order[0])[0].cfg
    L = RN.learner_factory("ppo", cfg, HP)(0)
    L.load_checkpoint(_blob(path))
    return L


# ------------------------------------------------------------------------------------------------ accounting
def test_units_complete_and_lifetime_accounting_is_exact(experiment):
    root, spec, units, summary = experiment
    assert all(u["status"] == "completed" for u in units.values())
    acc = {a["unit"].split("/")[1]: a for a in summary["lifetime_accounting"]}
    for name, a in acc.items():
        assert a["ok"], a
        assert a["stream_total_equals_sum_incremental"]
        assert all(n >= spec.budget for n in a["phase_incremental"])
    inc = acc["continual-s0"]["phase_incremental"]
    assert acc["continual-s0"]["lifetime_at_phase_end"] == [inc[0], inc[0] + inc[1]]
    assert acc["weight_only-s0"]["lifetime_at_phase_end"][1] == sum(acc["weight_only-s0"]["phase_incremental"])
    f = acc["fresh-s0"]
    assert f["lifetime_at_phase_end"] == f["phase_incremental"]            # no prior: a new learner per phase


def test_phase_records_carry_prior_and_lifetime(experiment):
    root, spec, units, _ = experiment
    for cond, inherit in (("continual", True), ("fresh", False), ("weight_only", True), ("permuted", True)):
        p1, p2 = _phase_ckpts(root, spec, cond, 1), _phase_ckpts(root, spec, cond, 2)
        n1 = p1[-1]["agent_environment_transitions"]
        prior2 = p2[0]["experience"]["prior_environmental"]["agent_environment_transitions"]
        assert prior2 == (n1 if inherit else 0), cond
        for c in p2:
            e = c["experience"]
            assert e["lifetime"]["agent_environment_transitions"] == prior2 + e["run"]["agent_environment_transitions"]


# ------------------------------------------------------------------------------------------------ operators
def test_continual_keeps_the_same_knowledge_across_the_boundary(experiment):
    root, spec, _, _ = experiment
    end1 = _learner(spec, root, _phase_ckpts(root, spec, "continual", 1)[-1]["path"])
    start2 = _learner(spec, root, _phase_ckpts(root, spec, "continual", 2)[0]["path"])
    assert end1.knowledge_state() == start2.knowledge_state()


def test_fresh_restores_the_recorded_initial_state(experiment):
    root, spec, _, _ = experiment
    init = (root / spec.stream_id / "fresh-s0" / "initial.ckpt").read_bytes()
    L0 = _learner(spec, root, root / spec.stream_id / "fresh-s0" / "initial.ckpt")
    start2 = _learner(spec, root, _phase_ckpts(root, spec, "fresh", 2)[0]["path"])
    assert start2.knowledge_state() == L0.knowledge_state() and init


def test_weight_only_and_permuted_operators(experiment):
    import jax
    root, spec, _, _ = experiment
    end1 = _learner(spec, root, _phase_ckpts(root, spec, "weight_only", 1)[-1]["path"])
    w2 = _learner(spec, root, _phase_ckpts(root, spec, "weight_only", 2)[0]["path"])
    init = _learner(spec, root, root / spec.stream_id / "weight_only-s0" / "initial.ckpt")
    leaves = lambda t: [np.asarray(x) for x in jax.tree_util.tree_leaves(t)]   # noqa: E731
    assert all(np.array_equal(a, b) for a, b in zip(leaves(end1.state["params"]), leaves(w2.state["params"])))
    assert all(np.array_equal(a, b) for a, b in zip(leaves(init.state["opt_state"]), leaves(w2.state["opt_state"])))
    assert int(w2.state["n_updates"]) == 0 and int(end1.state["n_updates"]) > 0
    pe = _learner(spec, root, _phase_ckpts(root, spec, "permuted", 1)[-1]["path"])
    p2 = _learner(spec, root, _phase_ckpts(root, spec, "permuted", 2)[0]["path"])
    a, b = leaves(pe.state["params"]), leaves(p2.state["params"])
    assert all(np.array_equal(np.sort(x.ravel()), np.sort(y.ravel())) for x, y in zip(a, b))   # same values
    assert any(not np.array_equal(x, y) for x, y in zip(a, b) if x.size > 1)                 # other places


def test_unavailable_operators_are_refused():
    from crucible6.config import WorldConfig
    from crucible6.learners.baselines import RandomLearner
    cfg = WorldConfig(height=8, width=8, n_agents=2, n_sources=1, horizon=10)
    L = RandomLearner(cfg, 0)
    with pytest.raises(TR.OperatorUnavailable):
        TR.apply("replay_flush", L, lambda s: RandomLearner(cfg, s), 0, L.save_checkpoint(), 2)
    with pytest.raises(TR.OperatorUnavailable):
        TR.apply("weight_only", L, lambda s: RandomLearner(cfg, s), 0, L.save_checkpoint(), 2)
    with pytest.raises(RuntimeError):            # a recorded initial state that is not the seed's regeneration
        TR.apply("fresh", L, lambda s: RandomLearner(cfg, s), 1, RandomLearner(cfg, 0).save_checkpoint(), 2)


# ------------------------------------------------------------------------------------------------ determinism, resume
def test_every_condition_starts_bit_identically(experiment):
    _, _, _, summary = experiment
    d = summary["determinism_phase1"]
    assert d["checked"] == 1 and d["identical"] == 1 and not d["mismatches"]


def test_resume_skips_completed_phases(experiment, tmp_path):
    root, spec, _, _ = experiment
    import shutil
    src = root / spec.stream_id
    dst = tmp_path / spec.stream_id
    shutil.copytree(src / "worlds", dst / "worlds")
    shutil.copytree(src / "chance", dst / "chance")
    shutil.copytree(src / "continual-s0", dst / "continual-s0")
    st = json.loads((dst / "continual-s0" / "state.json").read_text())
    for k in st["phases"]:                         # paths point into the copied tree
        ph = st["phases"][k]
        ph["dir"] = ph["dir"].replace(str(root), str(tmp_path))
        ph["final_checkpoint"]["path"] = ph["final_checkpoint"]["path"].replace(str(root), str(tmp_path))
    st["phases"]["2"]["status"] = "running"        # phase 2 interrupted
    (dst / "continual-s0" / "state.json").write_text(json.dumps(st))
    out = RN.StreamRunner(spec, "continual", 0, "ppo", tmp_path, hp_overrides=HP, keep="all",
                          log=lambda *a: None).run()
    assert out["status"] == "completed" and out["attempts"] == 2
    assert out["superseded"] and "p2.superseded-1" in out["superseded"][0]["dir"]
    a = _phase_ckpts(root, spec, "continual", 2)
    b = _phase_ckpts(tmp_path, spec, "continual", 2)
    assert [c["checkpoint_sha256"] for c in a] == [c["checkpoint_sha256"] for c in b]   # bit-identical re-run


# ------------------------------------------------------------------------------------------------ isolation
def test_no_label_in_any_learner_checkpoint_and_world_ids_are_opaque(experiment):
    root, spec, _, _ = experiment
    for cond in ("continual", "fresh", "weight_only", "permuted"):
        for k in (1, 2):
            for c in _phase_ckpts(root, spec, cond, k):
                blob = _blob(c["path"])
                assert not any(lbl in blob for lbl in LABELS), (cond, k)
                for w in c["experience"]["worlds"]:
                    assert re.fullmatch(r"cl-pool-[0-9a-f]{16}", w)


class _Spy:
    """A v5 object-path learner that records every input it receives (no fused core)."""
    seen: list = []

    def __new__(cls, cfg, seed):
        from crucible6.learners.interface import Learner

        class Spy(Learner):
            name, version = "spy", 1

            def initialize(self, cfg, seed):
                from crucible6.env.capabilities import action_space
                self.config, self.seed, self.space = cfg, int(seed), action_space(cfg)
                self.meta = {"experience": None, "counters": {}}

            def act(self, observation):
                from crucible6.env.capabilities import Action
                _Spy.seen.append(("act", observation))
                n = int(np.prod(np.asarray(observation.sensory_grid.grid).shape[:-3]))
                return Action(np.zeros((n,), np.int32), None)

            def observe(self, transition):
                _Spy.seen.append(("observe", transition))

            def update(self, budget=None):
                from crucible6.learners.interface import UpdateReport
                _Spy.seen.append(("update", budget))
                return UpdateReport(performed=False, skipped_reason="spy")

            def save_checkpoint(self):
                return json.dumps({"seed": self.seed, "meta": self.meta}, sort_keys=True).encode()

            def load_checkpoint(self, b):
                d = json.loads(b)
                self.seed, self.meta = d["seed"], d["meta"]

            def reset_episode_state(self, mask=None):
                pass

            def knowledge_state(self):
                return b"spy"

            def describe_architecture(self):
                from crucible6.learners.interface import COMPUTE_COUNTER_KEYS, CONTRACT_VERSION
                return {"learner": "spy", "contract_version": CONTRACT_VERSION,
                        "declared_priors": {"track": "D"}, "parameter_count": 0,
                        "external_memory": {"kind": None, "bytes": 0}, "training_mechanisms": [],
                        "compute_counters": {k: 0 for k in COMPUTE_COUNTER_KEYS}, "capabilities": [],
                        "trains": False}

        L = Spy()
        L.initialize(cfg, seed)
        return L


def _strings(x, out):
    if isinstance(x, (str, bytes)):
        out.add(x)
    elif isinstance(x, dict):
        for k, v in x.items():
            _strings(k, out)
            _strings(v, out)
    elif isinstance(x, (list, tuple)):
        for v in x:
            _strings(v, out)
    elif isinstance(x, np.ndarray) and x.dtype.kind in "SUO":
        out.add(str(x.dtype))
    return out


def test_spy_learner_receives_only_numeric_observations(tmp_path):
    from crucible6.env.experience import Transition
    from crucible6.env.observation import Observation
    spec = _spec(budget=40, within_budgets=(20,), n_world_slots=1)
    _Spy.seen = []
    cfg = RN.StreamWorlds(spec, tmp_path).pool(spec.order[0])[0].cfg
    st = RN.StreamRunner(spec, "continual", 0, "spy", tmp_path, make_learner=lambda s: _Spy(cfg, s), keep="all",
                         log=lambda *a: None).run()
    assert st["status"] == "completed"
    kinds = {k for k, _ in _Spy.seen}
    assert kinds == {"act", "observe", "update"}
    strings = set()
    for k, x in _Spy.seen:
        if k == "act":
            assert isinstance(x, Observation)
        if k == "observe":
            assert isinstance(x, Transition)
        _strings(x if k != "update" else (), strings)
    # nothing but numeric arrays ever reaches the learner; the only strings are the packed observation's two keys
    # (contract v5: observation_t_plus_1 may be packed {"grid", "vec"}), identical in every phase
    assert strings <= {"grid", "vec"}
    for k in (1, 2):
        for c in _phase_ckpts(tmp_path, spec, "continual", k):
            assert not any(lbl in _blob(c["path"]) for lbl in LABELS)


# ------------------------------------------------------------------------------------------------ evaluation
def test_evaluator_records_and_chance_cache(experiment):
    root, spec, _, _ = experiment
    from crucible6.telemetry import read_run_record
    recs = read_run_record(root / spec.stream_id / "continual-s0" / "p1" / "run_record.jsonl")
    evs = [r for r in recs if r["record_type"] == "evaluation"]
    assert evs and all(e["knowledge_state_unchanged"] for e in evs)
    for e in evs:
        caps = e["metrics"]["capabilities"]
        assert set(caps) == set(CAPS)
        for cid in CAPS:
            for role in ("acq", "ret"):
                v = caps[cid][role]
                assert v["status"] in ("MET", "NOT_MET") and len(v["per_world"]) == v["n_worlds"]
                assert set(v["chance"]) == {"random", "wait_only"}
    assert sorted(p.name for p in (root / spec.stream_id / "chance").glob("chance-*.json"))
    assert oct((root / spec.stream_id / "chance").stat().st_mode & 0o777) == "0o700"
    assert oct((root / spec.stream_id / "worlds").stat().st_mode & 0o777) == "0o700"


def test_chain_success_metric_on_synthetic_provenance():
    T, B, A = 6, 2, 2
    valid = np.ones((T, B, A), bool)
    r_star = np.full((T, B, A), -1, np.int16)
    cred = np.zeros((T, B, A), np.int32)
    # world 0 agent 0: REACT of r* (credit -10), then of the fuel q (+12): cumulative turns positive
    r_star[1, 0, 0], cred[1, 0, 0] = 1, -10
    r_star[3, 0, 0], cred[3, 0, 0] = 0, 12
    # world 0 agent 1: only -10 then +10: never positive
    r_star[1, 0, 1], cred[1, 0, 1] = 1, -10
    r_star[2, 0, 1], cred[2, 0, 1] = 0, 10
    # world 1 agent 0: positive credit from a reaction that is NOT a credit reaction of world 1
    r_star[2, 1, 0], cred[2, 1, 0] = 2, 30
    # world 1 agent 1: credit reaction, positive, but the agent was dead (invalid) on that tick
    r_star[4, 1, 1], cred[4, 1, 1] = 0, 5
    valid[4:, 1, 1] = False
    credit = np.array([[True, True, False], [True, True, False]])
    got = CAP.chain_success_agents({"valid": valid, "r_star": r_star, "credited": cred}, credit)
    assert got.tolist() == [[True, False], [False, False]]


# ------------------------------------------------------------------------------------------------ analysis, records
def test_analysis_outcomes_and_frozen_derivation(experiment):
    _, spec, _, summary = experiment
    acq = summary["acquisition"]
    conds = {a["condition"] for a in acq}
    assert conds == {"continual", "fresh", "weight_only", "permuted", "frozen_weights"}
    for a in acq:
        assert a["status"] in ("zero_shot", "acquired", "censored")
        assert (a["interval"] is None) == (a["status"] == "censored")
    fz = [a for a in acq if a["condition"] == "frozen_weights"]
    assert len(fz) == len(spec.order) and all(a["status"] in ("zero_shot", "censored") for a in fz)
    for t in summary["transfer"]["capability"]:
        assert t["reference_condition"] == "fresh"
        assert (t["estimate"] is None) == (not t["estimable"])
        if t["estimable"]:
            lo, hi = t["bounds"]
            assert lo <= t["estimate"] <= hi
    assert set(summary["retention_state_counts"]) <= set(("unmeasured", "unacquired", "acquired", "forgotten"))


def test_records_validate_and_fill_the_observatory(experiment):
    from crucible6.telemetry import read_run_record
    from crucible6.visualization import figures as G
    from crucible6.visualization.dataset import collect
    root, spec, _, summary = experiment
    for cond in ("continual", "fresh", "weight_only", "permuted"):
        recs = read_run_record(root / spec.stream_id / f"{cond}-s0" / "run_record.jsonl")
        kinds = {r.get("kind") for r in recs if r["record_type"] == "evaluation"}
        assert kinds == {"retention", "transfer"}
        ret = [r for r in recs if r.get("kind") == "retention"]
        assert {r["metrics"]["retention_state"] for r in ret} <= set(("unmeasured", "unacquired", "acquired",
                                                                       "forgotten"))
        xs = [r["agent_environment_transitions"] for r in recs if r["record_type"] == "checkpoint"]
        assert xs == sorted(xs)
    srec = read_run_record(root / "analysis" / EXP / "run_record.jsonl")
    assert any(r.get("kind") == "transfer" and "forward_transfer" in r["metrics"] for r in srec)
    assert all("acquisition_transitions" not in (r.get("metrics") or {}) for r in srec)
    D = collect(telemetry_roots=[root], include_historical=False, generated_at="2026-12-09T00:00:00Z",
                source_commit="0" * 40)
    figs = {f.gid: f for f in G.build_all(D)}
    for gid in ("G03", "G04", "G06", "G07"):
        assert figs[gid].status == "MEASURED", gid
    labels = {r["label"] for r in figs["G07"].rows}
    assert labels <= {"not acq.", "n/a", "measured"}
    assert any(r.get("group_by") == "capability" for r in figs["G04"].rows)
    assert (root / "analysis" / EXP / "retention_matrix.csv").exists()
