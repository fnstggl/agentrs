"""Phase 2 pilot driver (experiments/discovery/phase2/phase2_pilot.py; WS-EXP): smoke runs of every arm at tiny
budgets on tiny pools, learner isolation, accounting, the run record, checkpoint retention and resume.

These are SOFTWARE tests, never evidence of learning. The pools are tiny (a few worlds per type), evaluation runs 16
ticks, and CAM uses the small test configuration of tests/test_cam_adapter.py (TINY); the pilot itself runs
CAM-baseline unchanged."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

C6 = Path(__file__).resolve().parents[1]
DRIVER = C6 / "experiments" / "discovery" / "phase2" / "phase2_pilot.py"
TINY_CAM = {"model": {"d": 32, "dh": 48, "layers": 1, "heads": 2, "dk": 16, "dv": 16, "mem_slots": 16, "skills": 4,
                      "ds": 8, "da": 16, "ens": 2}, "seg_len": 4, "threads": 2}
FORBIDDEN = (b"mtype", b"hidden_parameters", b"roles", b"distractor", b"A-mixed", b"A-intake", b"thermal",
             b"ignition", b"catalysis", b"privileged")


def _load_driver():
    spec = importlib.util.spec_from_file_location("phase2_pilot_under_test", DRIVER)
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m                     # dataclasses resolve their module through sys.modules
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def P(tmp_path_factory):
    """The driver with tiny pools built once under a temporary root."""
    m = _load_driver()
    m.POOLS = {"train": ("train", 6, None), "heldout": ("test-same", None, 1), "novel": ("test-novel", None, 1)}
    m.D3_WORLDS = 2
    m.PSTORE_WORLDS = 3
    m.FAMILIAR_PER_TYPE = 1
    m.N_SLOTS = 2
    m.EVAL_TICKS = 16
    m.EVAL_EPISODES = {"heldout": 2, "novel": 1, "familiar": 1}
    m.CAM_OVERRIDES = copy.deepcopy(TINY_CAM)
    root = tmp_path_factory.mktemp("phase2")
    m.cmd_pools(_args(root=root, workers=1, only=None))
    m._root = root
    return m


class _A:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _args(**kw):
    base = {"root": None, "cpus": None, "run_id": None, "max_transitions": None, "resume": False, "soft_wall_s": None}
    base.update(kw)
    return _A(**base)


def _train(P, arm, seed=0, budget=600, **kw):
    return P.cmd_train(_args(root=P._root, arm=arm, seed=seed, max_transitions=budget, **kw))


def _records(P, run_id):
    from crucible6.telemetry.loader import load_run
    run = load_run(P.run_dir(run_id, P._root) / "run_record.jsonl")
    assert not run.chain_errors and not run.invalid_lines and not run.torn_lines
    return run


# ------------------------------------------------------------------------------------------------ pools
def test_pools_disjoint_balanced_and_mechanism_free(P):
    man = json.loads((P._root / "pools" / "manifest.json").read_text())
    pools = man["pools"]
    assert pools["heldout"]["mtype_counts"] == {t: 1 for t in P.MTYPES}
    assert pools["novel"]["mtype_counts"] == {t: 1 for t in P.MTYPES}
    sets = [set(v["seeds_requested"]) | set(v["seeds_used"]) for k, v in pools.items() if k != "familiar"]
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            assert not sets[i] & sets[j]
    # what the environment side loads (pool arrays and pool manifests) carries nothing of the hidden mechanism
    for f in sorted((P._root / "pools").glob("pool-*.json")):
        raw = f.read_bytes()
        assert not any(w in raw for w in FORBIDDEN), f
    for f in sorted((P._root / "pools").glob("pool-*.npz")):
        keys = np.load(f).files
        assert all(k.split("/", 1)[0][0] in "ps" for k in keys)
    # the evaluator directory is private
    assert (P._root / "evaluator").stat().st_mode & 0o077 == 0
    pool, ws, recs = P.load_pool("heldout", P._root)
    assert len(ws) == len(recs) == 5 and sorted(r["mtype"] for r in recs) == sorted(P.MTYPES)


# ------------------------------------------------------------------------------------------------ smoke per arm
@pytest.mark.parametrize("arm", ["random", "frozen", "ppo"])
def test_fused_arm_smoke_run_record_and_accounting(P, arm):
    res = _train(P, arm, budget=1200)
    rid = f"{arm}-s0"
    st = json.loads((P.run_dir(rid, P._root) / "state.json").read_text())
    assert st["status"] == "completed" and st["agent_environment_transitions"] >= 600
    run = _records(P, rid)
    types = [r["record_type"] for r in run.lines]
    assert types[0] == "run_start" and types[-1] == "run_end"
    start = run.lines[0]
    assert start["phase"] == "development" and start["condition"] == arm and start["experiment_id"] == P.EXPERIMENT_ID
    assert start["run_config"]["development"] is True and start["learner_seed"] == 0
    assert start["world_distribution"]["family"] == "A-mixed" and start["source_commit"]
    assert start["architecture"]["parameter_count"] >= 0
    evs = [r for r in run.lines if r["record_type"] == "evaluation"]
    cks = [r for r in run.lines if r["record_type"] == "checkpoint"]
    assert len(evs) == len(cks) >= 2 and cks[0]["agent_environment_transitions"] == 0
    for e in evs:
        assert e["frozen"] and e["knowledge_state_unchanged"] and e["kind"] == "competence"
        assert set(e["metrics"]["sets"]) == {"heldout", "novel", "familiar"}
        assert e["metrics"]["capability_d1_d2"]["status"] == "UNAVAILABLE"
        assert e["evaluation_transitions"] > 0
        for s in e["metrics"]["sets"].values():
            assert set(s["by_mtype"]) == set(P.MTYPES)
    end = run.lines[-1]
    exp = end["experience"]["run"]
    # exact accounting: active transitions only; evaluation separate; inactive slots reported, never experience
    assert exp["agent_environment_transitions"] + exp["inactive_slot_steps"] == exp["environment_ticks"] * 2
    assert exp["evaluation_transitions"] == sum(e["evaluation_transitions"] for e in evs)
    assert exp["agent_environment_transitions"] == st["agent_environment_transitions"]
    assert (exp["gradient_updates"] > 0) == (arm == "ppo")
    assert end["compute"]["cpu_seconds"] > 0 and end["compute"]["peak_rss_bytes"] > 0
    assert end["compute"]["inference_flops"] is not None
    assert (end["compute"]["training_flops"] > 0) == (arm == "ppo")
    # every kept checkpoint matches its recorded hash
    for c in st["checkpoints"]:
        assert hashlib.sha256(Path(c["path"]).read_bytes()).hexdigest() == c["checkpoint_sha256"]
    assert res["termination_reason"] == "budget_reached"


def test_frozen_and_random_never_change_weights_ppo_does(P):
    for arm in ("frozen", "ppo"):
        if not (P.run_dir(f"{arm}-s0", P._root) / "state.json").exists():
            _train(P, arm, budget=1200)

    def weights(arm):
        st = json.loads((P.run_dir(f"{arm}-s0", P._root) / "state.json").read_text())
        _, ws, _ = P.load_pool("train", P._root)
        out = []
        for c in (st["checkpoints"][0], st["checkpoints"][-1]):
            L = P.make_learner(arm, ws.cfg, 0)
            L.load_checkpoint(Path(c["path"]).read_bytes())
            out.append(L.knowledge_state())
        return out
    a0, a1 = weights("frozen")
    assert a0 == a1
    b0, b1 = weights("ppo")
    assert b0 != b1                  # PPO updated; frozen = PPO's initial weights for the same seed (params below)
    _, ws, _ = P.load_pool("train", P._root)
    f, p = P.make_learner("frozen", ws.cfg, 0), P.make_learner("ppo", ws.cfg, 0)
    import jax
    fl = jax.tree_util.tree_leaves(f.core.policy_params(f.state))
    pl = jax.tree_util.tree_leaves(p.core.policy_params(p.state))
    assert all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(fl, pl))


def test_cam_smoke_object_path_with_capability_scoring(P):
    _train(P, "cam", budget=80)
    rid = "cam-s0"
    st = json.loads((P.run_dir(rid, P._root) / "state.json").read_text())
    assert st["status"] == "completed" and st["agent_environment_transitions"] >= 80
    run = _records(P, rid)
    start = run.lines[0]
    assert start["path"] == "object" and start["condition"] == "cam"
    evs = [r for r in run.lines if r["record_type"] == "evaluation"]
    assert evs and all(e["evaluation_path"] == "object" and e["knowledge_state_unchanged"] for e in evs)
    cap = evs[-1]["metrics"]["capability_d1_d2"]
    assert cap["status"] == "ok" and cap["n_queries"] > 0
    assert "next_observation_embedding" in (cap["not_scoreable_outputs"] or [])
    assert run.lines[-1]["experience"]["run"]["gradient_updates"] > 0


# ------------------------------------------------------------------------------------------------ isolation
class Spy:
    """An object-path v5 learner (RandomLearner inside, no fused core) that records what reaches it."""

    def __init__(self, cfg, seed, log):
        from crucible6.learners.baselines import RandomLearner
        self.inner = RandomLearner(cfg, seed)
        self.log = log

    def __getattr__(self, k):
        return getattr(self.inner, k)

    def fused_core(self):
        return None

    def act(self, observation):
        from crucible6.env.observation import Observation
        assert isinstance(observation, (dict, Observation)), type(observation)
        if isinstance(observation, dict):
            assert set(observation) <= {"grid", "vec"}
            leaves = list(observation.values())
        else:
            leaves = [getattr(observation, f) for f in observation._fields]
        self.log.append(("act", type(observation).__name__, _blob(leaves)))
        return self.inner.act(observation)

    def observe(self, tr):
        from crucible6.env.experience import Transition
        assert type(tr) is Transition and tr._fields == ("observation_t", "action_t", "observation_t_plus_1",
                                                          "declared_reward", "terminated", "truncated", "active")
        self.log.append(("observe", "Transition", _blob([tr.declared_reward, tr.terminated, tr.truncated,
                                                          tr.active])))
        return self.inner.observe(tr)


def _blob(leaves) -> bytes:
    out = []
    for x in leaves:
        if x is None:
            continue
        if hasattr(x, "_fields"):
            out.append(_blob([getattr(x, f) for f in x._fields]))
            continue
        a = np.asarray(x)
        assert a.dtype.kind in "biuf", a.dtype                 # numbers only: no strings, no objects
        out.append(a.tobytes())
    return b"".join(out)


def test_learner_receives_only_v5_inputs_in_training_and_evaluation(P, monkeypatch):
    log = []
    real = P.make_learner

    def fake(arm, cfg, seed):
        return Spy(cfg, seed, log) if arm == "cam" else real(arm, cfg, seed)
    monkeypatch.setattr(P, "make_learner", fake)
    _train(P, "cam", seed=7, budget=40, run_id="spy-s7")
    kinds = {k for k, _, _ in log}
    assert kinds == {"act", "observe"}
    # nothing of the hidden mechanism or the family can be in a numbers-only input stream; and no record text either
    assert all(not any(w in b for w in FORBIDDEN) for _, _, b in log)
    st = json.loads((P.run_dir("spy-s7", P._root) / "state.json").read_text())
    for c in st["checkpoints"]:
        raw = Path(c["path"]).read_bytes()
        assert not any(w in raw for w in FORBIDDEN)


# ------------------------------------------------------------------------------------------------ resume
def test_pause_and_resume_continue_the_record_and_the_ledger(P):
    _train(P, "ppo", seed=3, budget=1500, soft_wall_s=0.0)
    d = P.run_dir("ppo-s3", P._root)
    st = json.loads((d / "state.json").read_text())
    assert st["status"] == "paused" and st["agent_environment_transitions"] == 0
    assert "--resume" in st["resume_command"] and "taskset" in st["resume_command"]
    assert "MKL_DYNAMIC=FALSE" in st["resume_command"]
    _train(P, "ppo", seed=3, budget=1500, resume=True)
    st2 = json.loads((d / "state.json").read_text())
    assert st2["status"] == "completed" and st2["agent_environment_transitions"] >= 1500
    assert len(st2["segments"]) == 2 and st2["segments"][1]["resumed"]
    run = _records(P, "ppo-s3")
    types = [r["record_type"] for r in run.lines]
    assert types.count("run_start") == 1 and "resume" in types and types[-1] == "run_end"
    cks = [r["agent_environment_transitions"] for r in run.lines if r["record_type"] == "checkpoint"]
    assert cks == sorted(cks) and cks[0] == 0
    assert st2["compute"]["wall_clock_seconds"] >= st["compute"]["wall_clock_seconds"]


def test_failure_keeps_last_consistent_state_and_resumes(P, monkeypatch):
    calls = {"n": 0}
    real = P.Phase2Evaluator.__call__

    def flaky(self, blob):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("injected evaluator failure")
        return real(self, blob)
    monkeypatch.setattr(P.Phase2Evaluator, "__call__", flaky)
    with pytest.raises(RuntimeError, match="injected"):
        _train(P, "random", seed=5, budget=1200)
    d = P.run_dir("random-s5", P._root)
    st = json.loads((d / "state.json").read_text())
    assert st["status"] == "failed" and "injected" in st["failure"]
    assert st["latest_checkpoint"]["agent_environment_transitions"] == 0 and len(st["evaluations"]) == 1
    monkeypatch.setattr(P.Phase2Evaluator, "__call__", real)
    _train(P, "random", seed=5, budget=1200, resume=True)
    st2 = json.loads((d / "state.json").read_text())
    assert st2["status"] == "completed" and st2["deleted_checkpoints"]          # the failed segment's orphan
    run = _records(P, "random-s5")
    assert [r["record_type"] for r in run.lines].count("failure") == 1


def test_checkpoint_retention_keeps_declared_targets_and_latest(P, monkeypatch):
    monkeypatch.setattr(P, "KEEP_TARGETS", (0,))          # CAM's retention policy with a one-target keep set
    _train(P, "cam", seed=4, budget=1200)
    st = json.loads((P.run_dir("cam-s4", P._root) / "state.json").read_text())
    kept = [c for c in st["checkpoints"] if Path(c["path"]).exists()]
    assert {c["agent_environment_transitions"] for c in kept} == {0, st["checkpoints"][-1]["agent_environment_transitions"]}
    assert len(st["deleted_checkpoints"]) == len(st["checkpoints"]) - 2


def test_summarize_builds_curves_and_comparisons(P):
    for arm in ("random", "ppo"):
        for seed in (0, 1):
            if not (P.run_dir(f"{arm}-s{seed}", P._root) / "state.json").exists():
                _train(P, arm, seed=seed, budget=1200)
    P.RESULTS = P._root / "results"
    out = P.cmd_summarize(_args(root=P._root))
    assert "ppo@0" in out["comparisons"] and "random@0" in out["comparisons"]
    c = out["comparisons"]["ppo@1000"]["heldout"]
    assert "caused/intake" in c and "vs_random" in c["return"] and "vs_init_paired" in c["return"]
    assert "screen_pass" in c["caused/intake"]
    assert out["runs"]["ppo-s0"]["chain_ok"] and out["accounting"]["ppo"]["transitions"] > 0


# ------------------------------------------------------------------------------------------------ scoring
def _ensure(P, arm, seeds=(0, 1), budget=1200):
    for s in seeds:
        if not (P.run_dir(f"{arm}-s{s}", P._root) / "state.json").exists():
            _train(P, arm, seed=s, budget=budget)


def test_score_runs_the_integrated_d3_verifier_and_writes_the_registry(P):
    from crucible6.discovery import registry as RG
    _ensure(P, "random")
    _ensure(P, "ppo")
    out = P.cmd_score(_A(root=P._root, arm="ppo", budget="1000", seeds="0,1", mtypes="intake"))
    rows = [r for r in out["rows"] if r.get("mtype")]
    assert len(rows) == 1 and rows[0]["verdict"] in ("VERIFIED", "REJECTED", "INCONCLUSIVE")
    rep = rows[0]["reproducibility"]
    assert rep["n_seeds"] == 2 and set(rep["tests"]) == {"random", "frozen", "wait_only",
                                                          "contingency_shuffled_replay"}
    reg = RG.Registry(P._root / "registry")
    reg.check()
    kinds = [r["extension"]["record_type"] for r in reg.candidates()]
    assert kinds.count("candidate") == 1 and kinds.count("verification_outcome") == 1
    cand = reg.candidates()[0]
    assert cand["learner_id"].endswith("/ppo") and cand["discovery_level"] == "D3"
    assert cand["extension"]["development"] is True
    assert (P._root / "scores" / P.SCORE_TAG / "d3-ppo-1000.json").exists()
    assert (P._root / "scores").stat().st_mode & 0o077 == 0


def test_a_verified_arm_claim_gives_one_verified_record_per_seed_run(P, monkeypatch, tmp_path):
    from crucible6.discovery import disc_verifier as DV
    from crucible6.discovery import registry as RG
    _ensure(P, "random")

    def fake_verify(self, claim, full=True):
        return {"verdict": "VERIFIED", "failed_checks": [], "protocol_sha256": "0" * 64, "scores": {},
                "checks": {c: {"status": "PASS"} for c in ("novelty", "reproducibility", "intervention",
                                                           "generalization", "attribution", "utility")}}
    monkeypatch.setattr(DV.DiscVerifier, "verify", fake_verify)
    import shutil
    root = tmp_path / "r"
    shutil.copytree(P._root, root, symlinks=True)
    for f in (root / "runs").glob("*/state.json"):              # re-point copied checkpoint paths
        f.write_text(f.read_text().replace(str(P._root), str(root)))
    P.cmd_score(_A(root=root, arm="random", budget="1000", seeds="0,1", mtypes="thermal"))
    reg = RG.Registry(root / "registry")
    ver = reg.verified()
    assert sorted(r["learner_id"] for r in ver) == ["random-s0", "random-s1"]
    for r in ver:
        vi = r["verification_interval"]
        assert vi["after_transitions"] < vi["by_transitions"] == r["total_training_transitions"]
    reg.check()


def test_summarize_writes_tables(P):
    _ensure(P, "random")
    _ensure(P, "ppo")
    P.RESULTS = P._root / "results2"
    out = P.cmd_summarize(_A(root=P._root))
    md = (P._root / "results2" / "tables.md").read_text()
    assert "Held-out learning curves" in md and "ppo@" in md and "Learns at all" in md
    assert set(out["learns_at_all"]) >= {"random", "ppo"}
    assert out["screen"]["ppo"]["intake"][0]["target"] == 0
    g = out["generalization"]["ppo@1000"]["heldout-familiar/return"]
    assert g is not None and "ci95" in g


def test_cam_adapter_version_is_recorded_and_versions_are_never_pooled(P, monkeypatch, tmp_path):
    """Lead, 2026-12-08 (C6-CAM-1): every CAM run records its adapter version and implementation; runs of different
    adapter versions never enter one group (a fixed-adapter rerun gets its own --tag)."""
    import shutil
    root = tmp_path / "r"
    root.mkdir()
    for d in ("pools", "evaluator"):
        (root / d).symlink_to(P._root / d)
    P.cmd_train(_args(root=root, arm="cam", seed=8, max_transitions=40))
    from crucible6.telemetry.loader import load_run
    start = load_run(root / "runs" / "cam-s8" / "run_record.jsonl").lines[0]
    lv = start["learner_version"]
    v50 = P.CAM_LABELS["5.0"]
    assert lv["adapter_label"] == v50 and lv["adapter_version"] == "5.0" and "C6-CAM-1" in lv["defect"]
    assert lv["implementation"] and lv["module_sha256"]
    assert start["run_config"]["extra"]["learner_version"]["adapter_label"] == v50
    assert start["run_config"]["extra"]["env"]["MKL_DYNAMIC"] in (None, "FALSE")
    ann = json.loads((root / "runs" / "cam-s8" / "annotations.json").read_text())
    assert ann["cam_adapter"]["adapter_label"] == v50
    assert P.load_runs(root)["cam"][8]["adapter"] == v50
    assert P.canonical_adapter("v5.0 (stale chunks after deaths)") == P.canonical_adapter(v50) == "5.0"
    monkeypatch.setattr(P, "cam_adapter_identity", lambda L=None: {"adapter_label": "v5.1-test", "adapter_version": 2,
                                                                   "implementation": "test"})
    P.cmd_train(_args(root=root, arm="cam", seed=9, max_transitions=40))
    with pytest.raises(RuntimeError, match="mixes adapter versions"):
        P.load_runs(root)
    shutil.rmtree(root / "runs" / "cam-s9")
    P.cmd_train(_args(root=root, arm="cam", seed=9, max_transitions=40, tag="v51"))
    groups = P.load_runs(root)
    assert groups["cam"][8]["adapter"] == v50 and groups["camv51"][9]["adapter"] == "v5.1-test"
    assert set(groups) == {"cam", "camv51"}


# ------------------------------------------------------------------------------------------------ arms 5-6 (amendment B)
@pytest.mark.parametrize("arm", ["wm_dreamer", "wm_dreamer_frozen", "ppo_icm"])
def test_added_arms_smoke_identity_family_and_exact_counters(P, arm):
    """The added development arms run through the same harness, evaluator and records: required identity block
    (feat), declared architecture family, imagined transitions as their own counter (never experience)."""
    _train(P, arm, budget=1200)
    rid = f"{arm}-s0"
    run = _records(P, rid)
    start, end = run.lines[0], run.lines[-1]
    assert start["condition"] == arm and start["identity"]["experiment_id"] == P.EXPERIMENT_ID
    assert start["identity"]["learner_version"] and start["identity"]["world_distribution_id"]
    assert start["architecture"]["family"] == P.ARM_FAMILY[arm]
    assert start["learner_version"]["added_by"] == "PROTOCOL.md amendment B"
    assert start["evaluation_protocol"]["evaluation_mode"] == "frozen_weights"
    exp = end["experience"]["run"]
    assert exp["agent_environment_transitions"] >= 1200 and end["record_type"] == "run_end"
    if arm == "wm_dreamer":
        assert exp["gradient_updates"] > 0 and exp["imagined_model_transitions"] > 0
        assert exp["imagined_model_transitions"] != exp["agent_environment_transitions"]
    if arm == "wm_dreamer_frozen":
        assert exp["gradient_updates"] == 0 and exp["imagined_model_transitions"] == 0
    if arm == "ppo_icm":
        assert exp["gradient_updates"] > 0 and exp["imagined_model_transitions"] == 0
        assert start["learner_version"]["ppo_hparams"] == P.ppo_hp().to_dict()
    evs = [r for r in run.lines if r["record_type"] == "evaluation"]
    assert evs and all(e["knowledge_state_unchanged"] for e in evs)
    cap = evs[-1]["metrics"]["capability_d1_d2"]["status"]
    assert cap == ("ok" if arm.startswith("wm_") else "UNAVAILABLE")


def test_wm_dreamer_score_runs_d3_and_in_context_d1_d2(P):
    from crucible6.discovery import registry as RG
    for s in (0, 1):
        if not (P.run_dir(f"wm_dreamer-s{s}", P._root) / "state.json").exists():
            _train(P, "wm_dreamer", seed=s, budget=1200)
    out = P.cmd_score(_A(root=P._root, arm="wm_dreamer", budget="1000", seeds="0,1", mtypes="intake"))
    kinds = [r.get("kind") or ("d3" if r.get("mtype") else None) for r in out["rows"]]
    assert "d3" in kinds and "capability" in kinds and "predictive_in_context" in kinds
    pr = next(r for r in out["rows"] if r.get("kind") == "predictive_in_context")
    for lvl in ("D1", "D2"):
        v = pr["types"]["intake"][lvl]
        assert v["verdict"] in ("VERIFIED", "REJECTED", "INCONCLUSIVE")
    d3 = next(r for r in out["rows"] if r.get("mtype"))
    assert set(d3["reproducibility"]["tests"]) >= {"random", "frozen", "wait_only", "contingency_shuffled_replay"}
    reg = RG.Registry(P._root / "registry")
    reg.check()
    lv = {r["discovery_level"] for r in reg.candidates() if r["learner_id"].endswith("/wm_dreamer")}
    assert lv >= {"D1", "D2", "D3"}


# ------------------------------------------------------------------------------------------------ CAM 5.0 vs 6.0
def test_cam_adapter_versions_are_separate_arms(P, tmp_path):
    """Lead 2026-12-09 (amendment C): `cam` builds adapter 5.0 (the pilot's checkpoints; byte-identical to the
    pilot's adapter per WS-CAM), `cam60` adapter 6.0; each run records its learner's own adapter version; 6.0 refuses
    5.0 checkpoints; the two never share a group."""
    root = tmp_path / "r"
    root.mkdir()
    for d in ("pools", "evaluator"):
        (root / d).symlink_to(P._root / d)
    _, ws, _ = P.load_pool("train", P._root)
    a, b = P.make_learner("cam", ws.cfg, 0), P.make_learner("cam60", ws.cfg, 0)
    assert a.adapter_version == "5.0" and b.adapter_version == "6.0"
    with pytest.raises(Exception):
        b.load_checkpoint(a.save_checkpoint())
    for arm in ("cam", "cam60"):
        P.cmd_train(_args(root=root, arm=arm, seed=1, max_transitions=80))
    g = P.load_runs(root)
    assert P.canonical_adapter(g["cam"][1]["adapter"]) == "5.0"
    assert P.canonical_adapter(g["cam60"][1]["adapter"]) == "6.0"
    from crucible6.telemetry.loader import load_run
    lv = load_run(root / "runs" / "cam60-s1" / "run_record.jsonl").lines[0]["learner_version"]
    assert lv["adapter_version"] == "6.0" and lv["arm"] == "cam60" and "defect" not in lv


def test_registry_annotation_labels_cam_records_without_rewriting(P, tmp_path):
    """REV_PHASE2_PILOT item 7: CAM registry records get their adapter label from a separate annotation keyed by the
    record's hash; the hash-chained registry itself is not touched."""
    from crucible6.discovery import disc_metric as DM
    from crucible6.discovery import registry as RG
    root = tmp_path / "r"
    root.mkdir()
    for d in ("pools", "evaluator"):
        (root / d).symlink_to(P._root / d)
    for arm in ("cam", "cam60"):
        P.cmd_train(_args(root=root, arm=arm, seed=1, max_transitions=40))
    _, ws, recs = P.load_pool("d3-fresh-intake", root)
    reg = RG.Registry(root / "registry")
    for arm in ("cam", "cam60", "ppo"):
        reg.append_candidate(RG.make_record(
            discovery_id=f"t-{arm}", learner_id=f"{P.EXPERIMENT_ID}/{arm}", architecture_commit="x",
            discovery_level="D3", fingerprint=DM.fingerprint(recs[0]), checkpoint_hash="0" * 64,
            evaluation_seed_commitment=ws.content_sha256(), record_type="candidate"))
    before = (root / "registry" / "candidates.jsonl").read_bytes()
    ann = P.registry_adapter_annotations(root)
    assert (root / "registry" / "candidates.jsonl").read_bytes() == before
    got = {r["arm"]: r for r in ann["records"]}
    assert set(got) == {"cam", "cam60"}
    assert got["cam"]["adapter_label"] == P.CAM_LABELS["5.0"] and got["cam60"]["adapter_label"] == P.CAM_LABELS["6.0"]
    lines = [json.loads(x) for x in before.decode().splitlines()]
    assert {r["record_sha256"] for r in ann["records"]} == {x["extension"]["record_sha256"] for x in lines[:2]}
