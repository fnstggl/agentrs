"""Phase 3 build (WS-P3B; PHASE3_PREREG_DRAFT revision 2 build items 9c-9k): the protocol module, the launcher and
mint guards (O1), the sealing script against a TEMPORARY stand-in for the sealed root, the driver (training without
in-process evaluation, kept grid, pause / crash / resume, accounting, refusals, post hoc evaluation and D3 scoring
through the learner process, the frozen-control table reuse and its ledger, the confirmation path), the start-moved
set builder, the contrast statistics and the fused-path input spy.

SOFTWARE tests on tiny development data (smoke settings: 2 seeds 950/951, grid 1e3 / 3e3, 4 world slots, 4-world
blocks; CAM in the small test configuration). The real sealed root is never opened, created or listed: every
sealed path below is under pytest's temporary directory."""
from __future__ import annotations

import copy
import importlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

C6 = Path(__file__).resolve().parents[1]
P3 = C6 / "experiments" / "discovery" / "phase3"
sys.path.insert(0, str(P3))

import contrast as CT  # noqa: E402
import guards as G  # noqa: E402
import p3_seal as SEAL  # noqa: E402
import phase3_driver as D  # noqa: E402
import protocol as PR  # noqa: E402

TINY_CAM = {"model": {"d": 32, "dh": 48, "layers": 1, "heads": 2, "dk": 16, "dv": 16, "mem_slots": 16, "skills": 4,
                      "ds": 8, "da": 16, "ens": 2}, "seg_len": 4, "threads": 2}


def _main(root, *argv):
    return D.main(["--smoke", "--root", str(root), "--sealed-root", str(Path(root) / "sealed-standin"), *argv])


@pytest.fixture(scope="module", autouse=True)
def real_root_standin(tmp_path_factory):
    """protocol.SEALED_ROOT is replaced by a temporary stand-in for the whole module (as WS-REV did): no guard, Ctx
    or sealing call in these tests resolves, stats or opens the real sealed root."""
    mp = pytest.MonkeyPatch()
    standin = tmp_path_factory.mktemp("real-root-standin")
    mp.setattr(PR, "SEALED_ROOT", str(standin))
    yield standin
    mp.undo()


@pytest.fixture(scope="module")
def run(tmp_path_factory, real_root_standin):
    """Smoke pools (development blocks) and trained ppo / cam (small test configuration) runs, built once."""
    mp = pytest.MonkeyPatch()
    mp.setitem(PR.ARM_SPECS, "cam", {"arm": "cam", "cam": {"adapter_version": "6.0", "overrides": TINY_CAM}})
    # a dedicated parent holding ONLY this smoke root: a registry scan of the parent (the smoke-flag test) must not
    # see other tests' temporary stores, which share the xdist worker's base temp directory (lead, D6-113)
    root = tmp_path_factory.mktemp("p3smoke-parent") / "p3smoke"
    root.mkdir()
    _main(root, "pools", "--dev")
    for arm in ("ppo", "cam"):
        for s in PR.SMOKE_PRIMARY_SEEDS:
            _main(root, "train", "--arm", arm, "--seed", str(s), "--role", "primary")
    yield root
    mp.undo()


def _state(root, rid):
    return json.loads((Path(root) / "runs" / rid / "state.json").read_text())


def _lines(root, rid):
    from crucible6.telemetry.loader import load_run
    r = load_run(Path(root) / "runs" / rid / "run_record.jsonl")
    assert not r.chain_errors and not r.invalid_lines and not r.torn_lines
    return r.lines


# ------------------------------------------------------------------------------------------------ protocol
def test_protocol_constants_match_the_draft():
    from crucible6.benchmarks.runner import L1_PPO
    from crucible6.discovery.disc_verifier import DISC_D3_V3, disc_protocol_sha256
    from crucible6.discovery import levels as LV
    from crucible6.learners import arm_factory as AF
    assert PR.L1_PPO == L1_PPO
    assert tuple(round(x, 4) for x in PR.LAMBDA) == (0.1615, 0.3385, 0.3385, 0.1615)
    assert abs(sum(PR.LAMBDA) - 1) < 1e-12
    assert disc_protocol_sha256(DISC_D3_V3) == PR.DISC_D3_V3_SHA256
    assert LV.VERIFIER["disc_episodes_per_world"] == PR.EPISODES_D3 == 4
    assert PR.d3_key_label("abcx4", "ppo@init", 50).startswith(LV.VERIFIER["bootstrap_stream_prefix"] + "/disc/")
    for spec in list(PR.ARM_SPECS.values()) + list(PR.OPTIONAL_ARMS.values()):
        AF.check_spec(spec)
    assert AF.path_of(PR.ARM_SPECS["cam"]) == "object" and AF.path_of(PR.ARM_SPECS["ppo"]) == "fused"
    assert PR.ARM_SPECS["wm_dreamer"]["dreamer_hp"] == "defaults"          # untuned for all (draft 2.2)
    seeds = [set(PR.PRIMARY_SEEDS), set(PR.CONFIRM_SEEDS), set(PR.SMOKE_PRIMARY_SEEDS), set(PR.SMOKE_CONFIRM_SEEDS)]
    assert all(not (a & b) for i, a in enumerate(seeds) for b in seeds[i + 1:])
    assert PR.candidate_tag("ppo", 1_000_000) == "ppo@1000000" and PR.init_tag("cam", True) == "cam-conf@init"
    assert PR.candidate_seed(PR.EXPERIMENT_ID, "eval", "A2-intake", "val", "00" * 32, 0) >= 2 ** 31
    assert PR.protocol_sha256() == PR.protocol_sha256() and len(PR.protocol_sha256()) == 64


# ------------------------------------------------------------------------------------------------ guards (O1)
def test_launcher_refuses_once_the_role_mint_receipt_exists(tmp_path, monkeypatch):
    root = tmp_path / "sealed-standin"
    sd = G.sealed_dir(root, PR.SMOKE_EXPERIMENT_ID)
    assert G.training_refusals(root, PR.SMOKE_EXPERIMENT_ID, "primary", 950, True) == []
    assert G.training_refusals(root, PR.SMOKE_EXPERIMENT_ID, "primary", 50, True)          # not a smoke seed
    (sd / "eval" / "sets").mkdir(parents=True)                                            # a mint has started
    assert any("started" in r for r in G.training_refusals(root, PR.SMOKE_EXPERIMENT_ID, "primary", 950, True))
    (sd / "eval" / "receipt.json").write_text("{}")
    r = G.training_refusals(root, PR.SMOKE_EXPERIMENT_ID, "primary", 950, True)
    assert any("eval mint receipt exists" in x for x in r)
    assert G.training_refusals(root, PR.SMOKE_EXPERIMENT_ID, "confirm", 960, True) == []  # confirmation still open
    (sd / "confirm").mkdir()
    (sd / "confirm" / "receipt.json").write_text("{}")
    assert G.training_refusals(root, PR.SMOKE_EXPERIMENT_ID, "confirm", 960, True)
    monkeypatch.setenv("P3_EVAL_SALT", "x")
    assert any("salt" in x for x in G.training_refusals(tmp_path / "other", PR.SMOKE_EXPERIMENT_ID, "primary", 950,
                                                        True))
    monkeypatch.delenv("P3_EVAL_SALT")
    # smoke runs never name the real root (a string check: the real root is not touched)
    assert G.is_real_root(PR.SEALED_ROOT) and G.is_real_root(PR.SEALED_ROOT + "/disc/x")
    assert not G.is_real_root(tmp_path) and not G.is_real_root(PR.SEALED_ROOT + "_other")
    with pytest.raises(G.RefusedError):
        D.Ctx(True, tmp_path, PR.SEALED_ROOT)


def test_driver_refuses_training_after_the_receipt_and_confirmation_without_a_discovery(run):
    sd = G.sealed_dir(Path(run) / "sealed-standin", PR.SMOKE_EXPERIMENT_ID)
    with pytest.raises(G.RefusedError, match="no confirmation is planned"):
        _main(run, "train", "--arm", "ppo", "--seed", "960", "--role", "confirm")
    with pytest.raises(G.RefusedError, match="not a primary seed"):
        _main(run, "train", "--arm", "ppo", "--seed", "50", "--role", "primary")
    (sd / "eval").mkdir(parents=True)
    (sd / "eval" / "receipt.json").write_text("{}")
    try:
        with pytest.raises(G.RefusedError, match="eval mint receipt exists"):
            _main(run, "train", "--arm", "ppo", "--seed", "950", "--role", "primary", "--resume")
    finally:
        (sd / "eval" / "receipt.json").unlink()
        (sd / "eval").rmdir()


def test_training_entry_point_imports_no_evaluator_discovery_or_sealing_module(run, tmp_path):
    """Draft 6.2: the training entry point has no import route to evalx, discovery or the sealing module (a fresh
    interpreter trains a smoke run, then lists what it imported)."""
    import shutil
    root = tmp_path / "imports"
    shutil.copytree(Path(run) / "pools", root / "pools")
    shutil.copytree(Path(run) / "evaluator", root / "evaluator")
    code = ("import sys; sys.path.insert(0, %r); import phase3_driver as D; "
            "D.SMOKE['budget'] = 1000; "
            "D.main(['--smoke', '--root', %r, 'train', '--arm', 'ppo', '--seed', '950', '--role', 'primary']); "
            "print('MODS', sorted(m for m in sys.modules if m.startswith(('crucible6.discovery', 'crucible6.evalx',"
            " 'crucible6.gen', 'crucible6.iso')) or m in ('p3_seal', 'contrast')))") % (str(P3), str(root))
    env = dict(os.environ, PYTHONPATH=str(C6 / "src"))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=900)
    assert out.returncode == 0, out.stderr[-3000:]
    mods = [ln for ln in out.stdout.splitlines() if ln.startswith("MODS")][-1]
    assert mods == "MODS []", mods
    assert json.loads((root / "runs" / "ppo-s950" / "state.json").read_text())["status"] == "completed"


def test_driver_content_hash_equals_the_world_set_hash(run):
    ctx = D.Ctx(True, run)
    pool, sha, _ = D.load_train_pool(ctx)
    _, ws, _ = D.load_train_set(ctx)
    assert sha == ws.content_sha256()


# ------------------------------------------------------------------------------------------------ training
@pytest.mark.parametrize("arm", ["ppo", "cam"])
def test_training_keeps_the_grid_without_in_process_evaluation_and_records_the_initial_checkpoint(run, arm):
    ctx = D.Ctx(True, run)
    for s in PR.SMOKE_PRIMARY_SEEDS:
        rid = PR.run_id(arm, s, "primary")
        st = _state(run, rid)
        assert st["status"] == "completed" and st["agent_environment_transitions"] >= ctx.budget(arm)
        lines = _lines(run, rid)
        types = [ln["record_type"] for ln in lines]
        assert "evaluation" not in types and types.count("run_start") == 1 and types[-1] == "run_end"
        start = lines[0]
        assert start["in_process_evaluation"] is False and start["training_role"] == "primary"
        assert start["experiment_id"] == PR.SMOKE_EXPERIMENT_ID
        kept = {c["agent_environment_transitions"] for c in st["checkpoints"] if Path(c["path"]).exists()}
        tg = {c["agent_environment_transitions"]: c["targets"] for c in st["checkpoints"]}
        for g in ctx.grid:                                   # every claim checkpoint kept
            assert any(g in tg[n] for n in kept)
        if arm == "cam":                                     # CAM: the grid + latest only; initial deleted, recorded
            assert 0 not in kept and st["deleted_checkpoints"]
            assert all(d["sha256"] for d in st["deleted_checkpoints"])
        else:
            assert 0 in kept
        cfg = D.load_train_pool(ctx)[0].cfg
        blob, info = D.kept_blob(ctx, rid, 0, arm, s, cfg)          # regenerated and checked against run start
        assert info["regenerated"] and info["sha256"] == st["initial_checkpoint_sha256"] == start[
            "initial_checkpoint_sha256"]
        led = st["ledger"]["run"]                         # exact accounting identities (REV_PHASE2_PILOT item 2)
        assert led["agent_environment_transitions"] + led["inactive_slot_steps"] == led["environment_ticks"] * 2
        assert led["evaluation_transitions"] == 0 and led["evaluation_environment_ticks"] == 0
        if arm == "ppo":
            assert led["replayed_transitions"] == 3 * led["agent_environment_transitions"]


def test_pause_and_crash_resume_keep_the_ledger_and_the_compute(run, monkeypatch):
    rid = "ppo-s951"
    # a fresh run under another root, so the module fixture is untouched
    root = Path(run).parent / "p3resume"
    root.mkdir(exist_ok=True)
    import shutil
    shutil.copytree(Path(run) / "pools", root / "pools", dirs_exist_ok=True)
    shutil.copytree(Path(run) / "evaluator", root / "evaluator", dirs_exist_ok=True)
    _main(root, "train", "--arm", "ppo", "--seed", "951", "--role", "primary", "--soft-wall-s", "0")
    st = _state(root, rid)
    assert st["status"] == "paused" and st["agent_environment_transitions"] == 0
    assert "--resume" in st["resume_command"] and "taskset" in st["resume_command"]
    calls = {"n": 0}
    H = D.make_harness_class

    def flaky(base):
        cls = H(base)
        real = cls._advance

        def adv(self):
            calls["n"] += 1
            if calls["n"] == 3:
                raise RuntimeError("injected crash")
            return real(self)
        cls._advance = adv
        return cls
    monkeypatch.setattr(D, "make_harness_class", flaky)
    with pytest.raises(RuntimeError, match="injected"):
        _main(root, "train", "--arm", "ppo", "--seed", "951", "--role", "primary", "--resume")
    st2 = _state(root, rid)
    assert st2["status"] == "failed" and "injected" in st2["failure"]
    assert st2["latest_checkpoint"] is not None
    monkeypatch.setattr(D, "make_harness_class", H)
    _main(root, "train", "--arm", "ppo", "--seed", "951", "--role", "primary", "--resume")
    st3 = _state(root, rid)
    assert st3["status"] == "completed" and len(st3["segments"]) == 3
    assert st3["compute"]["wall_clock_seconds"] >= st2["compute_offsets"]["wall_clock_seconds"]
    types = [ln["record_type"] for ln in _lines(root, rid)]
    assert types.count("run_start") == 1 and types.count("failure") == 1 and types.count("resume") == 2
    assert types[-1] == "run_end"
    cks = [c["agent_environment_transitions"] for c in st3["checkpoints"]]
    assert cks == sorted(cks) and cks[0] == 0


# ------------------------------------------------------------------------------------------------ evaluation, D3
@pytest.mark.parametrize("arm", ["ppo", "cam"])
def test_post_hoc_evaluation_on_familiar_and_start_moved_through_the_learner_process(run, arm):
    out = _main(run, "evaluate", "--arm", arm, "--role", "primary")
    assert set(out["sets"]) == {"familiar", "start_moved"}
    assert out["learner_process"]["landlock_abi"] >= 1
    sigs = out["learner_process"]["frame_signatures"]
    sent = {a[0] for s in sigs if s["direction"] == "to_learner" for a in s["arrays"]}
    assert sent <= (PR_ALLOWED := set(__import__("crucible6.learners.remote_protocol", fromlist=["x"])
                                       .LEARNER_BATCH_KEYS) | {"key"}), sent - PR_ALLOWED
    for rid, rows in out["runs"].items():
        assert "0" in rows and all(str(g) in rows for g in D.Ctx(True, run).grid)
        for row in rows.values():
            for name, m in row["sets"].items():
                assert m["episodes_per_world"] == PR.EPISODES_SECONDARY and m["evaluation_transitions"] > 0
                assert 0 <= m["overall"]["caused"] <= 1


def test_d3_scoring_reuses_the_frozen_control_table_and_its_ledger_is_bit_identical(run):
    """Draft 1.4.1 / item 9d: y_0 ('<arm>@init') is one table per (arm, type, block), identical at every claim
    checkpoint; a re-scoring in a NEW verifier recomputes it bit for bit (fused and object path); a ledger that
    disagrees is refused."""
    ctx = D.Ctx(True, run)
    for arm in ("ppo", "cam"):
        r1 = _main(run, "score", "--arm", arm, "--role", "primary", "--dev", "--types", "intake")
        assert [r["g"] for r in r1["rows"]] == list(ctx.grid)
        assert len({r["tables_sha256"]["y_0"] for r in r1["rows"]}) == 1          # the same frozen-control table
        assert all(r["transport"].startswith("separate learner process") for r in r1["rows"])
        lp = D.table_ledger_path(ctx, arm, "intake", "primary")
        led1 = json.loads(lp.read_text())
        r2 = _main(run, "score", "--arm", arm, "--role", "primary", "--dev", "--types", "intake")
        assert json.loads(lp.read_text()) == led1
        assert [r["tables_sha256"] for r in r2["rows"]] == [r["tables_sha256"] for r in r1["rows"]]
        z = np.load(ctx.paths()["tables"] / f"{arm}-primary-intake-{ctx.grid[0]}.npz")
        assert {"y_k", "y_0", "y_random", "r_k", "r_0", "r_random", "seeds"} <= set(z.files)
        assert all(len(v) == 64 for r in r1["rows"] for v in r["knowledge_state_after"].values()) or arm == "cam"
        t = CT.load_tables(ctx.paths()["tables"], arm, "intake", ctx.grid)
        assert t["y"].shape[0] == len(ctx.grid) and t["y0"].shape[0] == len(PR.SMOKE_PRIMARY_SEEDS)
    bad = {k: {"sha256": "0" * 64, "first_utc": "x"} for k in led1}
    lp.write_text(json.dumps(bad))
    with pytest.raises(RuntimeError, match="differs from the ledger"):
        _main(run, "score", "--arm", "cam", "--role", "primary", "--dev", "--types", "intake")
    lp.write_text(json.dumps(led1))
    man = json.loads((ctx.paths()["scores"] / "manifest-cam-primary.json").read_text())
    assert man["argv"] and man["SHA256SUMS"] and man["disc_protocol_sha256"] == PR.DISC_D3_V3_SHA256


def test_controls_are_scored_at_g0_with_their_initial_weights(run):
    r = _main(run, "score", "--arm", "frozen", "--role", "primary", "--dev", "--types", "intake")
    assert [x["g"] for x in r["rows"]] == [0] and r["rows"][0]["tables_sha256"]["y_k"] != ""
    row = r["rows"][0]
    assert row["checks"]["reproducibility"] in ("FAIL", "INCONCLUSIVE", "PASS")


def test_confirmation_path_runs_only_for_a_planned_discovery(run):
    """Fresh-seed confirmation (draft 1.3): nothing VERIFIED -> an empty plan and confirmation training refused; a
    (smoke-only) forced plan -> re-training with the confirmation seeds to the planned checkpoint, scored on the
    confirmation blocks with the fresh seeds' own initial weights as the frozen control."""
    plan = _main(run, "confirm-plan")
    assert plan["arms"] == {}
    with pytest.raises(G.RefusedError):
        D.main(["--root", str(run), "confirm-plan", "--force", "ppo:intake:1000"])     # registered mode: refused
    plan = _main(run, "confirm-plan", "--force", "ppo:intake:1000")
    assert plan["arms"]["ppo"]["budget"] == 1000 and plan["seeds"] == list(PR.SMOKE_CONFIRM_SEEDS)
    for s in PR.SMOKE_CONFIRM_SEEDS:
        _main(run, "train", "--arm", "ppo", "--seed", str(s), "--role", "confirm")
        st = _state(run, f"ppo-s{s}-conf")
        assert st["role"] == "confirm" and st["max_transitions"] == 1000 and st["status"] == "completed"
    r = _main(run, "score", "--arm", "ppo", "--role", "confirm", "--dev")
    assert [(x["mtype"], x["g"]) for x in r["rows"]] == [("intake", 1000)]
    assert r["rows"][0]["claim_id"] == "p3-ppo-conf-1000-intake"
    with pytest.raises(G.RefusedError, match="no confirmation is planned"):
        _main(run, "train", "--arm", "cam", "--seed", "960", "--role", "confirm")


# ------------------------------------------------------------------------------------------------ sealing
def _fake_runs(runs_root: Path, role: str, arms=PR.LEARNING_ARMS, status="completed", smoke=True):
    for arm in arms:
        for s in PR.seeds_for(role, smoke):
            rid = PR.run_id(arm, s, role)
            d = runs_root / "runs" / rid
            (d / "checkpoints").mkdir(parents=True, exist_ok=True)
            ck = d / "checkpoints" / "ckpt-000000001000.v5.msgpack"
            ck.write_bytes(f"{rid}".encode())
            rr = d / "run_record.jsonl"
            rr.write_text('{"x": 1}\n')
            import hashlib
            st = {"status": status, "checkpoints": [{"agent_environment_transitions": 1000, "targets": [1000],
                                                     "checkpoint_sha256": hashlib.sha256(ck.read_bytes()).hexdigest(),
                                                     "path": str(ck)}],
                  "initial_checkpoint_sha256": "0" * 64, "run_record": str(rr), "agent_environment_transitions": 1000}
            (d / "state.json").write_text(json.dumps(st))


def _git(repo, *a):
    return subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True, check=True)


def test_salts_train_pool_mint_and_verified_load_against_a_temporary_root(tmp_path, monkeypatch):
    root = tmp_path / "sealed-standin"
    runs = tmp_path / "runs-root"
    exp = PR.SMOKE_EXPERIMENT_ID
    rec = SEAL.init_salts(root, exp)
    sd = G.sealed_dir(root, exp)
    assert set(rec["commitments"]) == set(PR.SALT_ROLES)
    raw = (sd / "salts-receipt.json").read_text()
    for role in PR.SALT_ROLES:
        salt = (sd / "salts" / role).read_text()
        assert salt not in raw and len(salt) == 64
        assert (os.stat(sd / "salts" / role).st_mode & 0o777) == 0o600
    assert (os.stat(sd).st_mode & 0o777) == 0o700 and (os.stat(sd / "salts").st_mode & 0o777) == 0o700
    with pytest.raises(SEAL.SealError, match="already holds salts"):
        SEAL.init_salts(root, exp)
    # a development manifest that the train pool must avoid (its first candidate)
    dev = tmp_path / "dev-runs" / "x"
    dev.mkdir(parents=True)
    salt_t = (sd / "salts" / "train").read_text()
    c0 = PR.candidate_seed(exp, "train", PR.TRAIN_FAMILY, "train", salt_t, 0)
    (dev / "manifest.json").write_text(json.dumps({"pools": {"p": {"seeds_requested": [c0], "seeds_used": [c0]}}}))
    tr = SEAL.build_train_pool(root, runs, exp, n=5, scan_roots=[tmp_path / "dev-runs"])
    man = json.loads((runs / "pools" / "manifest.json").read_text())["pools"]["train"]
    assert man["n_worlds"] == 5 and c0 not in man["seeds_requested"] and tr["skipped"]
    assert all(s >= 2 ** 31 for s in man["seeds_requested"])
    assert (os.stat(runs / "evaluator").st_mode & 0o777) == 0o700
    # mint refusals: no committed checkpoint manifest yet
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.invalid")
    _git(repo, "config", "user.name", "t")
    _fake_runs(runs, "primary")
    ctx = D.Ctx(True, runs, root)
    mf = repo / "checkpoints-primary.json"
    D.cmd_sums(ctx, type("A", (), {"role": "primary", "out": str(mf)})())
    kw = dict(experiment_id=exp, n=2, types=("intake",), smoke=True, scan_roots=[tmp_path / "dev-runs"])
    with pytest.raises(SEAL.SealError, match="not tracked"):
        SEAL.mint(root, "eval", runs, mf, repo, **kw)
    _git(repo, "add", mf.name)
    _git(repo, "commit", "-qm", "manifest")
    mf.write_text(mf.read_text() + " ")
    with pytest.raises(SEAL.SealError, match="differs from its committed version"):
        SEAL.mint(root, "eval", runs, mf, repo, **kw)
    _git(repo, "checkout", "--", mf.name)
    with pytest.raises(SEAL.SealError, match="no remote branch"):
        SEAL.mint(root, "eval", runs, mf, repo, require_pushed=True, **kw)
    # a live primary training process refuses the eval mint
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", str(P3 / "phase3_driver.py"),
                          "--smoke", "train", "--role", "primary"])
    try:
        time.sleep(0.5)
        with pytest.raises(SEAL.SealError, match="training is alive"):
            SEAL.mint(root, "eval", runs, mf, repo, **kw)
    finally:
        p.kill()
        p.wait()
    monkeypatch.setenv("CRUCIBLE6_P3_SALT", "1")
    with pytest.raises(SEAL.SealError, match="salt-like"):
        SEAL.mint(root, "eval", runs, mf, repo, **kw)
    monkeypatch.delenv("CRUCIBLE6_P3_SALT")
    # a run changed after the manifest
    st = runs / "runs" / "ppo-s950" / "state.json"
    good = st.read_text()
    st.write_text(good.replace('"completed"', '"running"'))
    with pytest.raises(SEAL.SealError, match="has not ended"):
        SEAL.mint(root, "eval", runs, mf, repo, **kw)
    st.write_text(good)
    assert G.training_refusals(root, exp, "primary", 950, True) == []
    rec = SEAL.mint(root, "eval", runs, mf, repo, **kw)
    assert set(rec["sets"]) == {"F-intake", "N-intake"} and rec["test_config"]
    assert rec["checkpoint_manifest"]["git"]["commit"]
    assert any("receipt exists" in r for r in G.training_refusals(root, exp, "primary", 950, True))
    with pytest.raises(SEAL.SealError, match="exist already"):
        SEAL.mint(root, "eval", runs, mf, repo, **kw)
    sets, rep = SEAL.load_verified(root, "eval", exp, spot_check=-1, allow_test=True)
    F, frec = sets["F-intake"]
    N, _ = sets["N-intake"]
    assert len(F) == 2 and {r["mtype"] for r in frec} == {"intake"}
    train = set(man["seeds_requested"]) | set(man["seeds_used"])
    for ws in (F, N):
        assert all(s >= 2 ** 31 for s in ws.seeds) and not (set(ws.seeds) & train)
    assert not set(F.seeds) & set(N.seeds)
    with pytest.raises(SEAL.SealError, match="test-configuration"):
        SEAL.load_verified(root, "eval", exp)
    with pytest.raises(SEAL.SealError, match="registered commitment"):
        SEAL.load_verified(root, "eval", exp, registered="0" * 64, allow_test=True)
    f = sd / "eval" / "sets" / "F-intake.npz"
    data = f.read_bytes()
    os.chmod(f, 0o600)
    f.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    with pytest.raises(SEAL.SealError):
        SEAL.load_verified(root, "eval", exp, allow_test=True)


def test_selection_skips_colliding_candidates_and_is_deterministic():
    salt = "ab" * 32
    exp = PR.SMOKE_EXPERIMENT_ID
    c = [PR.candidate_seed(exp, "eval", "A2-intake", "val", salt, i) for i in range(3)]
    a = SEAL.select(exp, "eval", "A2-intake", "val", salt, 2, {"x": {c[0]}}, batch=3)
    b = SEAL.select(exp, "eval", "A2-intake", "val", salt, 2, {"x": {c[0]}}, batch=3)
    assert a["seeds_requested"] == b["seeds_requested"] == c[1:3]
    assert a["skipped"] == {"x": 1} and a["skipped_indices"] == [0] and a["candidates_tried"] == 3


# ------------------------------------------------------------------------------------------------ start-moved
def test_start_moved_set_moves_every_agent_to_another_reachable_free_cell():
    from crucible6.discovery import disc_metric as DM
    from crucible6.discovery.start_moved import free_cells, start_moved_set
    from crucible6.gen.disc.common import reachable_mask
    ws, recs = DM.family_set("A2-mixed", 6, "train", start=PR.SMOKE_DEV_START)
    sm, srecs, moves = start_moved_set(ws, recs)
    sm2, _, _ = start_moved_set(ws, recs)
    assert sm.content_sha256() == sm2.content_sha256() != ws.content_sha256()
    assert srecs == recs and sm.provenance["kind"] == "variant/start_moved"
    for i, (p0, s0, p1, s1) in enumerate(zip(ws.params, ws.states, sm.params, sm.states)):
        for k in p0:
            assert np.array_equal(np.asarray(p0[k]), np.asarray(p1[k]))
        for k in s0:
            if k not in ("agent_pos", "agent_dir"):
                assert np.array_equal(np.asarray(s0[k]), np.asarray(s1[k])), k
        old = [tuple(int(v) for v in x) for x in np.asarray(s0["agent_pos"])]
        new = [tuple(int(v) for v in x) for x in np.asarray(s1["agent_pos"])]
        assert len(set(new)) == len(new) and not set(new) & set(old)
        free = free_cells(ws.cfg, p0, s0)
        for j, c in enumerate(new):
            assert reachable_mask(np.asarray(s0["cell_terrain"]), old[j])[c] and free[c]
        assert [m["to"] for m in moves[i]["agents"]] == [list(c) for c in new]


def test_familiar_set_takes_only_movable_worlds_and_start_moved_never_fails():
    """D6-114: a world with an agent sealed in a pocket cannot be start-moved; the familiar set skips it (the next
    movable world of that type takes its place) and records it, so the start-moved set is always buildable."""
    from crucible6 import schema
    from crucible6.discovery import disc_metric as DM
    from crucible6.discovery import worlds as WD
    from crucible6.discovery.start_moved import StartMoveError, candidate_counts, movable, start_moved_set
    ws, recs = DM.family_set("A2-mixed", 12, "train", start=PR.SMOKE_DEV_START)
    assert all(movable(ws.cfg, p, s) for p, s in zip(ws.params, ws.states))
    # seal agent 1 of world 0 in: ROCK on its four neighbours
    s0 = {k: np.array(v, copy=True) for k, v in ws.states[0].items()}
    y, x = (int(v) for v in np.asarray(s0["agent_pos"])[1])
    H, W = s0["cell_terrain"].shape[:2]
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        if 0 <= y + dy < H and 0 <= x + dx < W:
            s0["cell_terrain"][y + dy, x + dx] = schema.TERRAIN_ROCK
    assert candidate_counts(ws.cfg, ws.params[0], s0)[1] == 0 and not movable(ws.cfg, ws.params[0], s0)
    bad = WD.WorldSet(ws.cfg, [dict(p) for p in ws.params], [s0] + [dict(s) for s in ws.states[1:]],
                      list(ws.aliases), None if ws.seeds is None else list(ws.seeds), {})
    with pytest.raises(StartMoveError):
        start_moved_set(bad.subset([0]), recs[:1])
    per = 1
    plain, none_skipped = D._familiar(recs, per, ws)
    assert none_skipped == [] and plain == D.familiar_indices(recs, per, ws)
    idx, skipped = D._familiar(recs, per, bad)
    assert 0 in plain and 0 not in idx and skipped == [0]
    t0 = recs[0]["mtype"]
    nxt = next(i for i in range(1, len(recs)) if recs[i]["mtype"] == t0)
    assert nxt in idx and D.familiar_indices(recs, per, bad) == idx
    assert set(idx) - {nxt} == set(plain) - {0}
    start_moved_set(bad.subset(idx), [recs[i] for i in idx])          # never raises on a movable selection
    assert D._familiar(recs, len(recs), ws)[0] == list(range(len(recs)))  # a small pool keeps every world
    only = [i for i in range(len(recs)) if recs[i]["mtype"] == t0]
    with pytest.raises(G.RefusedError):                                  # short because a world was skipped
        D._familiar(recs, len(only), bad)


def test_evaluation_refuses_familiar_sets_that_differ_from_the_pools_manifest(run, tmp_path):
    """D6-114 review: the evaluation path re-derives the familiar / start-moved sets and must match what `pools`
    recorded (indices and both content hashes), or refuse."""
    import shutil
    root = tmp_path / "p3"
    for d in ("pools", "evaluator"):
        shutil.copytree(Path(run) / d, root / d)
    ctx = D.Ctx(smoke=True, root=root, sealed_root=Path(run) / "sealed-standin")
    sets = D.secondary_sets(ctx)
    assert len(sets["familiar"][0]) == len(sets["start_moved"][0]) > 0
    mf = root / "pools" / "manifest.json"
    man = json.loads(mf.read_text())
    for key, bad in (("familiar", {"content_sha256": "0" * 64}), ("start_moved", {"content_sha256": "0" * 64}),
                     ("familiar", {"train_indices": man["pools"]["familiar"]["train_indices"][1:]})):
        m2 = json.loads(json.dumps(man))
        m2["pools"][key].update(bad)
        mf.write_text(json.dumps(m2))
        with pytest.raises(G.RefusedError):
            D.secondary_sets(ctx)
    del man["pools"]["start_moved"]
    mf.write_text(json.dumps(man))
    with pytest.raises(G.RefusedError):
        D.secondary_sets(ctx)


# ------------------------------------------------------------------------------------------------ contrast
def _tables(tmp, arm, mtype, gains, base=0.02, S=5, W=64, sd=0.02, seed=0, role="primary", grid=PR.CLAIM_GRID):
    rng = np.random.default_rng(seed)
    y0 = np.clip(base + sd * rng.standard_normal((S, W)), 0, 1)
    yr = np.clip(0.01 + 0.01 * rng.standard_normal((S, W)), 0, 1)
    yr = np.clip(0.01 + 0.0 * yr, 0, 1)
    for g, gain in zip(grid, gains):
        yk = np.clip(y0 + gain + sd * rng.standard_normal((S, W)), 0, 1)
        np.savez(Path(tmp) / f"{arm}-{role}-{mtype}-{g}.npz", y_k=yk, y_0=y0, y_random=yr, seeds=np.arange(50, 50 + S))


def test_contrast_floor_directional_and_equivalence_rules(tmp_path):
    t = "intake"
    _tables(tmp_path, "cam", t, (0.0, 0.0, 0.0, 0.0), seed=1)              # nobody learns -> floor
    _tables(tmp_path, "ppo", t, (0.0, 0.0, 0.0, 0.0), seed=2)
    _tables(tmp_path, "wm_dreamer", t, (0.20, 0.30, 0.35, 0.40), seed=3)   # learns, more than CAM -> SLOWER
    _tables(tmp_path, "ppo_icm", t, (0.0, 0.0, 0.0, 0.0), seed=4)
    out = CT.analyse(tmp_path, PR.SMOKE_EXPERIMENT_ID, types=(t,), seeds=tuple(range(50, 55)), n_boot=2000, rule="r2")
    c = out["contrasts"]
    assert c["intake|ppo"]["verdict"] == "NOT ANSWERED (floor)" and c["intake|ppo"]["floor"]["at_floor"]
    assert c["intake|wm_dreamer"]["verdict"] == "SLOWER" and c["intake|wm_dreamer"]["delta_ci95"][1] < 0
    assert c["intake|wm_dreamer"]["family"] == "F1" and c["intake|wm_dreamer"]["confirmatory"]
    tw = c["intake|wm_dreamer"]["tau"]                      # descriptive only (draft 1.5; D6-111 R4)
    assert "verdict" not in tw and tw["descriptive"] and tw["cam"]["censored"] and not tw["x"]["censored"]
    assert tw["status"] == "estimable" and tw["rho"] > 0
    assert c["intake|ppo"]["tau"]["status"] == "NOT ESTIMABLE" and c["intake|ppo"]["tau"]["rho"] is None
    assert set(out["families"]["F1"]["members"]) == {"intake|ppo", "intake|wm_dreamer", "intake|ppo_icm"}
    # both learn at the same rate -> NO DIFFERENT (TOST at every checkpoint and on the AUC)
    t2 = "thermal"
    _tables(tmp_path, "cam", t2, (0.20, 0.25, 0.30, 0.30), seed=5, sd=0.005)
    _tables(tmp_path, "ppo", t2, (0.20, 0.25, 0.30, 0.30), seed=6, sd=0.005)
    out2 = CT.analyse(tmp_path, PR.SMOKE_EXPERIMENT_ID, types=(t2,), seeds=tuple(range(50, 55)), n_boot=2000,
                      competitors=("ppo",), rule="r2")
    c2 = out2["contrasts"]["thermal|ppo"]
    assert c2["verdict"] == "NO DIFFERENT" and c2["family"] == "F2" and "objective-limited" in c2["label"]
    assert max(c2["p_tost"]) == c2["p_nd"]
    # a late-only difference passes the AUC TOST but not the checkpoint-wise TOSTs
    t3 = "ignition"
    _tables(tmp_path, "cam", t3, (0.20, 0.20, 0.20, 0.33), seed=7, sd=0.004)
    _tables(tmp_path, "ppo", t3, (0.20, 0.20, 0.20, 0.20), seed=8, sd=0.004)
    c3 = CT.analyse(tmp_path, PR.SMOKE_EXPERIMENT_ID, types=(t3,), seeds=tuple(range(50, 55)), n_boot=2000,
                    competitors=("ppo",), rule="r2")["contrasts"]["ignition|ppo"]
    assert c3["p_tost"][0] < 0.05 and c3["p_tost"][4] > 0.05 and "NO DIFFERENT" not in c3["verdict"]


def test_contrast_refuses_a_frozen_table_that_changes_across_checkpoints(tmp_path):
    _tables(tmp_path, "cam", "intake", (0, 0, 0, 0))
    f = tmp_path / f"cam-primary-intake-{PR.CLAIM_GRID[2]}.npz"
    z = dict(np.load(f))
    z["y_0"] = z["y_0"] + 1e-9
    np.savez(f, **z)
    with pytest.raises(ValueError, match="differs across claim checkpoints"):
        CT.load_tables(tmp_path, "cam", "intake", PR.CLAIM_GRID)


def test_discovery_readout_needs_fresh_seed_confirmation():
    prim = [{"arm": "cam", "mtype": "intake", "g": g, "verdict": v} for g, v in
            zip(PR.CLAIM_GRID, ("REJECTED", "VERIFIED", "VERIFIED", "REJECTED"))]
    prim += [{"arm": "ppo", "mtype": "intake", "g": g, "verdict": "REJECTED"} for g in PR.CLAIM_GRID]
    prim += [{"arm": "ppo_icm", "mtype": "intake", "g": 1_000_000, "verdict": "VERIFIED"}]
    conf = [{"arm": "cam", "mtype": "intake", "g": 300_000, "verdict": "VERIFIED"},
            {"arm": "ppo_icm", "mtype": "intake", "g": 1_000_000, "verdict": "REJECTED"}]
    r = CT.discovery_readout(prim, conf)
    assert r["cam|intake"] == {"status": "confirmed", "T_VER": [100_000, 300_000]}
    assert r["ppo|intake"]["status"] == "right-censored"
    assert r["ppo_icm|intake"]["status"] == "first VERIFIED, not confirmed"


# ------------------------------------------------------------------------------------------------ fused-path spy
class SpyCore:
    """Wraps a fused core; records what every functional entry point receives (keys of dict arguments)."""

    def __init__(self, base, log):
        object.__setattr__(self, "_b", base)
        object.__setattr__(self, "_log", log)

    def policy_step(self, params, hidden, obs, first, key):
        self._log.append(("policy_step", tuple(sorted(obs))))
        return self._b.policy_step(params, hidden, obs, first, key)

    def policy_value(self, params, hidden, obs, first):
        self._log.append(("policy_value", tuple(sorted(obs))))
        return self._b.policy_value(params, hidden, obs, first)

    def update_ex(self, params, opt_state, extra, batch, rng, axis_name=None):
        self._log.append(("update_ex", tuple(sorted(batch))))
        return self._b.update_ex(params, opt_state, extra, batch, rng, axis_name=axis_name)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_b"), name)


@pytest.mark.parametrize("arm", ["ppo", "ppo_icm", "wm_dreamer"])
def test_fused_arms_receive_only_learner_batch_keys_in_training_and_evaluation(run, monkeypatch, tmp_path, arm):
    """REV_PHASE2_PILOT nice-to-have (build item 9i): the fused path's spy, as the object path's. In training
    (FusedRunner through the Phase 3 launcher) every policy step / value sees only {grid, vec} and every update batch
    only LEARNER_BATCH_KEYS; in evaluation (in-process engine and the learner process) the policy sees {grid, vec}
    and the learner process receives only LEARNER_BATCH_KEYS fields plus the sampling key."""
    from crucible6.env.experience import LEARNER_BATCH_KEYS
    from crucible6.learners import arm_factory as AF
    log = []
    real = AF.make

    def spying(spec, cfg, seed):
        L = real(spec, cfg, seed)
        core = L.fused_core()
        spy = SpyCore(core, log)
        L.fused_core = lambda: spy
        return L
    monkeypatch.setattr(AF, "make", spying)
    root = tmp_path / "spy"
    import shutil
    shutil.copytree(Path(run) / "pools", root / "pools")
    shutil.copytree(Path(run) / "evaluator", root / "evaluator")
    monkeypatch.setitem(D.SMOKE, "budget", 1_000)
    _main(root, "train", "--arm", arm, "--seed", "950", "--role", "primary")
    kinds = {k for k, _ in log}
    assert {"policy_step", "update_ex"} <= kinds, kinds
    for k, keys in log:
        if k in ("policy_step", "policy_value"):
            assert set(keys) == {"grid", "vec"}, (k, keys)
        else:
            assert set(keys) <= LEARNER_BATCH_KEYS, (k, set(keys) - LEARNER_BATCH_KEYS)
    # evaluation: the in-process engine (as calibrated) gives the policy only {grid, vec}
    from crucible6 import jaxb  # noqa: F401
    from crucible6.discovery import disc_metric as DM
    from crucible6.discovery import o2
    from crucible6.discovery import rollout as RO
    log.clear()
    ws, recs = DM.family_set("A2-intake", 2, "val", start=PR.SMOKE_DEV_START)
    L = AF.make(PR.ARM_SPECS[arm], ws.cfg, 950)
    core = L.fused_core()
    RO.run_episode(ws.cfg, core, core.policy_params(L.state), ws, RO.policy_key("spy"), T=8)
    assert log and all(set(keys) == {"grid", "vec"} for _, keys in log)
    monkeypatch.setattr(AF, "make", real)
    frames = []
    with o2.LearnerProcess(ws.cfg, PR.ARM_SPECS[arm], spy=lambda d, h, b: frames.append((d, h))) as proc:
        pol = o2.RemoteFusedPolicy(proc, proc.load(950, real(PR.ARM_SPECS[arm], ws.cfg, 950).save_checkpoint(),
                                                   "fused"), 950)
        o2.run_split_episode(ws.cfg, pol, ws, RO.policy_key("spy"), T=8)
    sent = {a["name"] for d, h in frames if d == "to_learner" for a in h["arrays"]}
    assert sent <= LEARNER_BATCH_KEYS | {"key"} and {"grid", "vec", "first", "key"} <= sent


# ------------------------------------------------------------------------------------------------ contrast: pinned
def test_contrast_definitions_pinned_on_hand_made_replicates():
    """Draft 1.4.2 definitions on hand-made replicate vectors (this transcription, independent of WS-STAT's)."""
    rep = np.array([-0.10, -0.04, 0.0, 0.02, 0.06])
    assert CT.p_le(rep, 0.0) == 4 / 6 and CT.p_ge(rep, 0.0) == 4 / 6
    assert CT.p_le(rep, -0.05) == 2 / 6 and CT.p_ge(rep, 0.05) == 2 / 6
    assert CT.p_tost(rep, 0.05) == 2 / 6
    assert CT.ci(np.arange(101.0), 2.5, 97.5) == [2.5, 97.5] and CT.ci(np.arange(101.0), 5, 95) == [5.0, 95.0]
    assert CT.seed_rule(5) == 4 and CT.seed_rule(2) == 2
    lam = PR.trapezoid_log_weights()
    w = np.diff(np.log10(PR.CLAIM_GRID))
    exact = np.array([w[0], w[0] + w[1], w[1] + w[2], w[2]]) / 2
    assert np.allclose(lam, exact / exact.sum(), rtol=0, atol=1e-15)


def _c(delta_ci95, p_two, p_nd, cam_above=5, x_above=0, at_floor=False, S=5):
    return {"delta_ci95": delta_ci95, "p_two": p_two, "p_nd": p_nd, "floor": {"at_floor": at_floor},
            "seed_rule": {"cam_seeds_above_x": cam_above, "x_seeds_above_cam": x_above,
                          "required_cam": CT.seed_rule(S), "required_x": CT.seed_rule(S)}}


def test_contrast_verdict_rule_pinned_on_hand_made_cases():
    """Draft 1.4.4 table row by row."""
    assert CT.verdict(_c([0.1, 0.2], 0.001, 0.9, at_floor=True), 0.001, 0.9) == "NOT ANSWERED (floor)"
    assert CT.verdict(_c([0.1, 0.2], 0.001, 0.001, at_floor=True), 0.001, 0.001) == "NOT ANSWERED (floor)"
    assert CT.verdict(_c([0.1, 0.2], 0.001, 0.9), 0.001, 0.9) == "FASTER"
    assert CT.verdict(_c([0.1, 0.2], 0.001, 0.9, cam_above=3), 0.001, 0.9) == "INCONCLUSIVE"     # 4-of-5 rule
    assert CT.verdict(_c([0.1, 0.2], 0.001, 0.9), 0.06, 0.9) == "INCONCLUSIVE"                  # Holm p
    assert CT.verdict(_c([-0.01, 0.2], 0.001, 0.9), 0.001, 0.9) == "INCONCLUSIVE"               # CI side
    assert CT.verdict(_c([-0.2, -0.1], 0.001, 0.9, cam_above=0, x_above=4), 0.001, 0.9) == "SLOWER"
    assert CT.verdict(_c([0.01, 0.02], 0.001, 0.01), 0.001, 0.01) == "FASTER (within the equivalence margin)"
    assert CT.verdict(_c([-0.01, 0.01], 0.5, 0.01, cam_above=2), 0.5, 0.01) == "NO DIFFERENT"
    assert CT.verdict(_c([-0.01, 0.01], 0.5, 0.2, cam_above=2), 0.5, 0.2) == "INCONCLUSIVE"


def test_tau_interpolation_and_censoring_pinned():
    import math
    g = PR.CLAIM_GRID
    L, c = CT.tau_log10(np.array([0.1, 0.2, 0.3, 0.4]), g, 0.15, 3e6)
    assert not c and abs(L - (5 + 0.5 * (math.log10(3e5) - 5))) < 1e-12
    L, c = CT.tau_log10(np.array([0.2, 0.0, 0.0, 0.0]), g, 0.15, 3e6)
    assert not c and L == 5.0                                                          # left-censored at g1
    L, c = CT.tau_log10(np.array([0.0, 0.0, 0.0, 0.1]), g, 0.15, 3e6)
    assert c and abs(L - math.log10(3e6)) < 1e-12                                     # right-censored


def test_fixture_runner_equals_the_driver_analysis(tmp_path):
    """run_fixture (the cross-implementation entry point) gives the driver's numbers and verdicts."""
    _tables(tmp_path, "cam", "intake", (0.0, 0.05, 0.2, 0.3), seed=11)
    _tables(tmp_path, "ppo", "intake", (0.0, 0.0, 0.05, 0.1), seed=12)
    full = CT.analyse(tmp_path, PR.SMOKE_EXPERIMENT_ID, types=("intake",), seeds=tuple(range(50, 55)), n_boot=1000,
                      competitors=("ppo",))
    t = {a: CT.load_tables(tmp_path, a, "intake", PR.CLAIM_GRID) for a in ("cam", "ppo")}
    fx = {"m_star": PR.M_STAR_BY_TYPE["intake"], "n_boot": 1000,
          "cases": {"intake|ppo": {"stream": PR.contrast_stream(PR.SMOKE_EXPERIMENT_ID, "intake", "ppo"),
                                   **{k: {"y": t[a]["y"].tolist(), "y0": t[a]["y0"].tolist(), "yr": t[a]["yr"].tolist()}
                                      for k, a in (("cam", "cam"), ("x", "ppo"))}}}}
    got = CT.run_fixture(json.loads(json.dumps(fx)))
    assert got["intake|ppo"] == CT.canonical(full["contrasts"]["intake|ppo"])


def test_the_inference_method_is_one_swappable_component(tmp_path):
    """D6-108: the p-values and CIs come from one component; the rest of the decision only calls its interface. A stub
    with fixed answers drives the verdict (no alternative method is implemented)."""
    _tables(tmp_path, "cam", "intake", (0.2, 0.3, 0.3, 0.3), seed=21)
    _tables(tmp_path, "ppo", "intake", (0.2, 0.3, 0.3, 0.3), seed=22)

    class Fixed:
        name = "stub"

        def __init__(self, p, lo):
            self.p, self.lo = p, lo

        def compare(self, cam_m, x_m, stream):
            outer = self

            class C:
                def p_le(self, c):
                    return outer.p

                def p_ge(self, c):
                    return outer.p

                def p_two(self):
                    return outer.p

                def ci(self, lo, hi):
                    return [outer.lo, outer.lo + 1]

                def arm_ci(self, arm, lo, hi):
                    return [0.01, 1.0]

                def detects(self, arm, alpha=0.05):
                    return {"passes": True}
            return C()
    kw = dict(types=("intake",), seeds=tuple(range(50, 55)), competitors=("ppo",))
    v = lambda inf: CT.analyse(tmp_path, PR.SMOKE_EXPERIMENT_ID, inference=inf, **kw)["contrasts"]["intake|ppo"]  # noqa
    assert v(Fixed(0.5, -1.0))["verdict"] == "INCONCLUSIVE" and v(Fixed(0.5, -1.0))["inference"] == "stub"
    assert v(Fixed(0.001, -1.0))["verdict"] == "NO DIFFERENT"
    assert CT.analyse(tmp_path, PR.SMOKE_EXPERIMENT_ID, n_boot=500, **kw)["contrasts"]["intake|ppo"][
        "inference"].startswith("seed-permutation")                       # the D6-109 default
    assert CT.analyse(tmp_path, PR.SMOKE_EXPERIMENT_ID, n_boot=500, rule="r2", **kw)["contrasts"]["intake|ppo"][
        "inference"].startswith("hierarchical-bootstrap")



# ------------------------------------------------------------------------------------------------ WS-REV guard fixes
def test_rev_a_a_registered_run_refuses_any_sealed_root_but_the_real_one(tmp_path, real_root_standin):
    """WS-REV bypass (a): with the eval receipt in the real root, a registered run pointed at another root trained."""
    exp = PR.EXPERIMENT_ID
    rp = G.receipt_path(G.sealed_dir(real_root_standin, exp), "eval")
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text("{}")
    try:
        assert any("receipt exists" in r for r in G.training_refusals(real_root_standin, exp, "primary", 50, False))
        other = tmp_path / "other-root"
        other.mkdir()
        r = G.training_refusals(other, exp, "primary", 50, False)
        assert any("real sealed root only" in x for x in r)
        with pytest.raises(G.RefusedError, match="real sealed root"):
            D.Ctx(False, tmp_path / "runs", other)
        assert D.Ctx(False, tmp_path / "runs").sealed_root == Path(PR.SEALED_ROOT)
        with pytest.raises(SEAL.SealError, match="real sealed root"):
            SEAL.init_salts(other, exp)
        with pytest.raises(SEAL.SealError, match="real sealed root"):
            SEAL.mint(other, "eval", tmp_path / "runs", tmp_path / "m.json", tmp_path, exp)
        with pytest.raises(SystemExit):
            SEAL.main(["verify", "--role", "eval", "--sealed-root", str(other)])
    finally:
        rp.unlink()


def test_rev_b_a_symlink_to_the_real_root_is_the_real_root(tmp_path, real_root_standin):
    """WS-REV bypass (b): a smoke run reached the real root through a symlink (string comparison)."""
    link = tmp_path / "link-to-real"
    os.symlink(real_root_standin, link)
    assert G.is_real_root(link) and G.is_real_root(link / "disc" / "x") and G.is_exact_real_root(link)
    assert any("real sealed root" in x for x in G.training_refusals(link, PR.SMOKE_EXPERIMENT_ID, "primary", 950,
                                                                     True))
    with pytest.raises(G.RefusedError):
        D.Ctx(True, tmp_path / "runs", link)
    with pytest.raises(SEAL.SealError):
        SEAL.init_salts(link, PR.SMOKE_EXPERIMENT_ID)


def test_rev_c_live_training_is_seen_in_both_argv_forms_and_through_its_lock(tmp_path):
    """WS-REV bypass (c): a training process started with '--role=primary' was invisible to the mint's scan. Both
    forms are read now, and every training run holds an flock the mint checks."""
    procs = []
    try:
        for argv in (["--role", "primary"], ["--role=primary"]):
            procs.append(subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)",
                                           str(P3 / "phase3_driver.py"), "--smoke", "train", *argv]))
        time.sleep(0.5)
        live = G.running_training_processes("primary", True)
        assert all(p.pid in live for p in procs)
    finally:
        for p in procs:
            p.kill()
            p.wait()
    runs = tmp_path / "runs-root"
    d = runs / "runs" / "ppo-s950"
    holder = subprocess.Popen([sys.executable, "-c", "import fcntl, os, sys, time; d = sys.argv[1]; "
                               "os.makedirs(d, exist_ok=True); fd = os.open(d + '/training.lock', os.O_RDWR | "
                               "os.O_CREAT); fcntl.flock(fd, fcntl.LOCK_EX); print('held', flush=True); "
                               "time.sleep(60)", str(d)], stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "held"
        assert G.held_training_locks(runs, "primary") == ["ppo-s950"] and G.held_training_locks(runs, "confirm") == []
        assert any("lock ppo-s950" in r for r in G.mint_refusals("eval", True, runs))
        assert not G.mint_refusals("confirm", True, runs)
        with pytest.raises(G.RefusedError, match="another process trains"):
            G.hold_training_lock(d, "primary", True)
    finally:
        holder.kill()
        holder.wait()
    assert G.held_training_locks(runs, "primary") == []                   # released when the process ended
    fd = G.hold_training_lock(d, "primary", True)                         # and this process can take it
    assert G.held_training_locks(runs, "primary") == ["ppo-s950"]
    G.release_training_lock(fd)
    assert G.held_training_locks(runs, "primary") == []


def _temp_registry(tmp_path, monkeypatch, commitments: dict, entries: int = 1) -> Path:
    """A temporary experiment registry (protocol.EXPERIMENT_REGISTRY replaced) whose Phase 3 entry carries the given
    salt commitments at the registered fields (the real docs/EXPERIMENT_REGISTRY.json is never read or written)."""
    e = {"id": PR.EXPERIMENT_ID, "seeds": {}}
    for role, (top, block, field) in PR.REGISTRY_SALT_FIELDS.items():
        e[top].setdefault(block, {})[field] = commitments.get(role, f"[[SLOT: {role} salt commitment]]")
    f = tmp_path / "EXPERIMENT_REGISTRY.json"
    f.write_text(json.dumps({"schema": "crucible6.experiments/1", "rules": [], "experiments": [e] * entries}))
    monkeypatch.setattr(PR, "EXPERIMENT_REGISTRY", str(f))
    return f


def _registered_flow(tmp_path, real_root_standin, monkeypatch):
    """Registered-id salts, a 5-world training pool and committed fake runs on the stand-in real root, and a temporary
    registry entry with the receipt's commitments."""
    root, runs, exp = Path(real_root_standin), tmp_path / "runs-root", PR.EXPERIMENT_ID
    sd = G.sealed_dir(root, exp)
    if not (sd / "salts-receipt.json").exists():
        SEAL.init_salts(root, exp)
    _temp_registry(tmp_path, monkeypatch, json.loads((sd / "salts-receipt.json").read_text())["commitments"])
    if not (runs / "pools" / "manifest.json").exists():
        SEAL.build_train_pool(root, runs, exp, n=5)
    _fake_runs(runs, "primary", smoke=False)
    repo = tmp_path / "repo"
    repo.mkdir(exist_ok=True)
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.invalid")
    _git(repo, "config", "user.name", "t")
    ctx = D.Ctx(False, runs)
    mf = repo / "checkpoints-primary.json"
    D.cmd_sums(ctx, type("A", (), {"role": "primary", "out": str(mf)})())
    _git(repo, "add", mf.name)
    _git(repo, "commit", "-qm", "manifest")
    return root, runs, exp, sd, repo, mf


def test_rev_d_e_registered_mint_needs_the_pushed_manifest_and_marks_before_the_salt(tmp_path, real_root_standin,
                                                                                    monkeypatch):
    """WS-REV (d): a registered mint without --require-pushed went ahead; it is mandatory now. (e): the mint wrote
    nothing that closed training until after world selection; it now writes MINTING before it reads any salt, and
    re-checks live training immediately before writing."""
    root, runs, exp, sd, repo, mf = _registered_flow(tmp_path, real_root_standin, monkeypatch)
    kw = dict(experiment_id=exp, n=2, types=("intake",), smoke=False)
    with pytest.raises(SEAL.SealError, match="no remote branch"):
        SEAL.mint(root, "eval", runs, mf, repo, require_pushed=False, **kw)       # the flag cannot switch it off
    assert not (sd / "eval" / G.MARKER).exists()
    # D6-111 R5: the registered mint checks the receipt against the REGISTRY's commitment before the marker
    com = json.loads((sd / "salts-receipt.json").read_text())["commitments"]
    real_git0 = SEAL.git_committed
    monkeypatch.setattr(SEAL, "git_committed", lambda path, repo_, require_pushed=False: dict(
        real_git0(path, repo_, False), pushed=True))
    for bad, msg in (({}, "not a filled sha256"), ({"eval": "ab" * 32}, "does not match the registered"),
                     ({"eval": com["eval"].upper()}, "not a filled sha256")):
        _temp_registry(tmp_path, monkeypatch, dict(com, **bad) if bad else {"train": com["train"]})
        with pytest.raises(SEAL.SealError, match=msg):
            SEAL.mint(root, "eval", runs, mf, repo, **kw)
        assert not (sd / "eval" / G.MARKER).exists()                         # refused before anything closes training
    _temp_registry(tmp_path, monkeypatch, com, entries=2)
    with pytest.raises(SEAL.SealError, match="holds 2 entries"):
        SEAL.mint(root, "eval", runs, mf, repo, **kw)
    reg = _temp_registry(tmp_path, monkeypatch, com)
    # (e) the marker exists, and closes training, when the salt is read
    seen = {}
    real_read = SEAL.read_salt
    real_git = SEAL.git_committed

    def spy_read(sdir, experiment_id, role, registered=None):
        seen["marker"] = (sdir / role / G.MARKER).exists()
        seen["refusals"] = G.training_refusals(root, exp, "primary", 50, False)
        return real_read(sdir, experiment_id, role, registered)
    monkeypatch.setattr(SEAL, "git_committed", lambda path, repo_, require_pushed=False: dict(
        real_git(path, repo_, False), pushed=True))                              # stand-in for a pushed commit
    monkeypatch.setattr(SEAL, "read_salt", spy_read)
    # a training run that starts DURING the mint (it takes its lock while worlds are being selected): nothing is
    # written and the marker stays, so training stays closed
    real_select = SEAL.select
    lock = {}

    def select_while_training_starts(*a, **k):
        if "fd" not in lock:
            lock["fd"] = G.hold_training_lock(runs / "runs" / "ppo-s50", "primary", False)
        return real_select(*a, **k)
    monkeypatch.setattr(SEAL, "select", select_while_training_starts)
    with pytest.raises(SEAL.SealError, match="started during the mint"):
        SEAL.mint(root, "eval", runs, mf, repo, **kw)
    G.release_training_lock(lock["fd"])
    assert seen["marker"] and any("mint has started" in r for r in seen["refusals"])
    assert (sd / "eval" / G.MARKER).exists() and not (sd / "eval" / "sets").exists()
    assert any("mint has started" in r for r in G.training_refusals(root, exp, "primary", 50, False))
    with pytest.raises(SEAL.SealError, match="mint was started"):
        SEAL.mint(root, "eval", runs, mf, repo, **kw)                            # never silently re-minted
    # a clean mint (marker removed by the lead after review): receipt, the copied manifest, the scorer's check
    os.remove(sd / "eval" / G.MARKER)
    monkeypatch.setattr(SEAL, "select", real_select)
    rec = SEAL.mint(root, "eval", runs, mf, repo, **kw)
    assert rec["checkpoint_manifest"]["git"]["pushed"] is True
    sets, rep = SEAL.load_verified(root, "eval", exp, spot_check=1, allow_test=True)
    man = json.loads(mf.read_text())
    assert rep["checkpoint_manifest"] == man
    # the scorer's load checks the salt against the registry too: a salt that matches only its own receipt is refused
    good = reg.read_text()
    _temp_registry(tmp_path, monkeypatch, dict(com, eval="cd" * 32))
    with pytest.raises(SEAL.SealError, match="registered commitment"):
        SEAL.load_verified(root, "eval", exp, spot_check=1, allow_test=True)
    seen = {}
    real_lv = SEAL.load_verified                     # the driver's registered load passes the registry's commitment

    def spy_lv(*a, **k):
        seen.update(k)
        return real_lv(*a, **dict(k, allow_test=True, spot_check=1))       # (this mint is a test configuration)
    monkeypatch.setattr(SEAL, "load_verified", spy_lv)
    with pytest.raises(SEAL.SealError, match="registered commitment"):
        D.load_blocks(D.Ctx(False, runs), "eval", False)
    assert seen["registered"] == "cd" * 32
    reg.write_text(good)
    assert D.load_blocks(D.Ctx(False, runs), "eval", False)[1]["sets"] and seen["registered"] == com["eval"]
    monkeypatch.setattr(SEAL, "load_verified", real_lv)
    ck = man["runs"]["ppo-s50"]["checkpoints"][0]
    D.check_against_manifest(man, "ppo-s50", 1000, {"sha256": ck["sha256"], "transitions": ck["transitions"]})
    with pytest.raises(RuntimeError, match="differs from the manifest"):
        D.check_against_manifest(man, "ppo-s50", 1000, {"sha256": "0" * 64, "transitions": ck["transitions"]})
    with pytest.raises(RuntimeError, match="initial checkpoint differs"):
        D.check_against_manifest(man, "ppo-s50", 0, {"sha256": "1" * 64, "transitions": 0})
    with pytest.raises(RuntimeError, match="not in the checkpoint manifest"):
        D.check_against_manifest(man, "ppo-s99", 1000, {"sha256": ck["sha256"], "transitions": 1000})
    f = sd / "eval" / "checkpoint-manifest.json"
    f.write_bytes(f.read_bytes() + b" ")
    with pytest.raises(SEAL.SealError, match="copied checkpoint manifest"):
        SEAL.load_verified(root, "eval", exp, spot_check=1, allow_test=True)


def test_rev_config_sent_to_the_learner_process_must_be_the_training_configuration(run):
    from crucible6.config import WorldConfig
    from crucible6.discovery import o2
    ctx = D.Ctx(True, run)
    good = D.train_config_json(ctx)
    cfg = WorldConfig.from_json(good)
    other = json.loads(good)
    other["horizon"] = int(other["horizon"]) + 1
    with pytest.raises(o2.LearnerProcessError, match="training configuration"):
        o2.LearnerProcess(cfg, PR.ARM_SPECS["random"], expected_config_json=json.dumps(other))
    with D.learner_process(ctx, cfg, "random") as proc:
        assert proc.pid != os.getpid()


# ------------------------------------------------------------------------------------------------ registry, D1/D2, compute
def test_scorer_writes_registry_records_once_and_the_observatory_renders_them(run, tmp_path):
    """Lead round 2 item 5: the scorer writes candidate + verification_outcome records (existing schema) once per
    claim; a confirmed claim writes verified records (one per primary seed run); the Observatory reads and renders
    them (explicit store paths; under a smoke root they would be flagged as smoke and never counted)."""
    from crucible6.discovery import disc_metric as DM
    from crucible6.discovery import registry as RG
    from crucible6.visualization import dataset as DS
    from crucible6.visualization import report as RP
    ctx = D.Ctx(True, run)
    _main(run, "score", "--arm", "ppo", "--role", "primary", "--dev", "--types", "intake")
    reg = D.registry(ctx)
    reg.check()                                                            # both hash chains intact
    cands = reg.candidates()
    for g in ctx.grid:
        did = D.claim_discovery_id(ctx, "ppo", "primary", "intake", g, DM.fingerprint(
            D.load_blocks(ctx, "eval", True)[0]["F-intake"][1][0])["law_key"])
        kinds = [r["extension"]["record_type"] for r in cands if r["discovery_id"] == did or
                 r["extension"].get("answers") == did]
        assert kinds == ["candidate", "verification_outcome"], kinds
        assert reg.outcome_of(did)["verification_status"] in ("rejected", "inconclusive", "verified")
    n = len(cands)
    _main(run, "score", "--arm", "ppo", "--role", "primary", "--dev", "--types", "intake")
    assert len(reg.candidates()) == n                                      # a re-scoring does not append again
    # a confirmed claim (synthetic VERIFIED verdicts: the smoke learners verify nothing)
    blocks = D.load_blocks(ctx, "confirm", True)[0]
    F, frec = blocks["Fc-intake"]
    fp = DM.fingerprint(frec[0])
    p = ctx.paths()["scores"] / "d3-ppo-primary-intake.json"
    prim = json.loads(p.read_text())
    saved = p.read_text()
    assert [r["g"] for r in prim["rows"]] == list(ctx.grid)
    prim["rows"][1]["verdict"] = "VERIFIED"                               # first VERIFIED at the second claim point
    p.write_text(json.dumps(prim))
    try:
        res = {"verdict": "VERIFIED", "checks": {c: {"status": "PASS"} for c in ("novelty", "reproducibility",
                                                                                "intervention", "generalization",
                                                                                "attribution", "utility")},
               "protocol_sha256": "x" * 64, "disc_protocol_sha256": PR.DISC_D3_V3_SHA256, "scores": {}}
        g, prev = ctx.grid[1], ctx.grid[0]
        infos = {s: {"sha256": "c" * 64, "transitions": g} for s in PR.SMOKE_CONFIRM_SEEDS}
        assert D.register_claim(ctx, "ppo", "confirm", "intake", prev, res, infos, F, fp, "commit", prev).get(
            "verified_records", []) == []                                    # not the first VERIFIED checkpoint
        out = D.register_claim(ctx, "ppo", "confirm", "intake", g, res, infos, F, fp, "commit", g)
        assert len(out["verified_records"]) == len(PR.SMOKE_PRIMARY_SEEDS)
        ver = reg.verified()
        assert {r["learner_id"] for r in ver} == {f"ppo-s{s}" for s in PR.SMOKE_PRIMARY_SEEDS}
        assert all(r["verification_interval"] == {"checkpoint": f"ppo@{g}", "after_transitions": prev,
                                                  "by_transitions": g} for r in ver)
        assert all(r["extension"]["verification"]["T_VER"] == [prev, g] for r in ver)
        assert D.register_claim(ctx, "ppo", "confirm", "intake", g, res, infos, F, fp, "commit", g)["written"] is False
    finally:
        p.write_text(saved)
    # the Observatory reads and renders them
    Dset = DS.collect(telemetry_roots=[str(ctx.paths()["runs"])], candidate_paths=[str(reg.root / reg.CANDIDATES)],
                      verified_paths=[str(reg.root / reg.VERIFIED)], include_historical=False,
                      generated_at="2026-12-09T00:00:00Z", source_commit="test")
    assert len(Dset.candidates.records) == len(reg.candidates())
    ids = {r["discovery_id"] for r in Dset.verified_discoveries}
    assert ids == {r["discovery_id"] for r in ver}
    from crucible6.visualization.figures import verified_for
    run950 = next(r for r in Dset.runs if r.run_id == "ppo-s950")
    assert [x["discovery_id"] for x in verified_for(Dset, run950)]
    res = RP.generate(tmp_path / "reports", Dset, plotly=False)
    html_all = "".join(f.read_text(errors="replace") for f in Path(res["latest"]).rglob("*.html"))
    assert any(i in html_all for i in ids)
    # found under a registry root above a smoke directory, the same stores are flagged (never counted)
    assert "smoke" in Path(run).name
    flagged = DS.collect(registry_roots=[str(Path(run).parent)], include_historical=False, generated_at="x",
                         source_commit="t")
    assert flagged.verified.records
    assert not flagged.verified_discoveries


def test_a_control_in_the_confirmation_plan_neither_blocks_the_mint_nor_becomes_a_discovery(run, tmp_path):
    """D6-111 R7 (REV_PHASE3_FINAL A6): a plan with a learning arm (ppo) and a control re-verified at g0 (random).
    REV2's crash: `sums --role confirm` read runs/random-s960-conf/state.json (FileNotFoundError), so a control in
    the plan blocked the confirm mint for every arm. Now controls are skipped by sums and by the mint's manifest
    check, and a control VERIFIED on the confirmation block trips the INVALID wire instead of a verified record."""
    from types import SimpleNamespace
    from crucible6.discovery import disc_metric as DM
    root = tmp_path / "p3"
    ctx = D.Ctx(True, root, root / "sealed-standin")
    plan = {"schema": "crucible6/phase3-confirm-plan/v1", "experiment_id": ctx.experiment_id, "forced": True,
            "seeds": list(PR.SMOKE_CONFIRM_SEEDS),
            "arms": {"ppo": {"types": {"intake": 1000}, "checkpoints": [1000], "budget": 1000, "training": True},
                     "random": {"types": {"intake": 0}, "checkpoints": [0], "budget": 0, "training": False}}}
    ctx.paths()["plans"].mkdir(parents=True)
    (ctx.paths()["plans"] / "confirm-plan.json").write_text(json.dumps(plan))
    _fake_runs(root, "confirm", arms=("ppo",))
    with pytest.raises(FileNotFoundError):                  # the read that crashed REV2's probe: no control run exists
        (D.run_dir(ctx, PR.run_id("random", PR.SMOKE_CONFIRM_SEEDS[0], "confirm")) / "state.json").read_text()
    repo = tmp_path / "repo"
    repo.mkdir()
    for c in (("init", "-q"), ("config", "user.email", "t@example.invalid"), ("config", "user.name", "t")):
        _git(repo, *c)
    mf = repo / "checkpoints-confirm.json"
    man = D.cmd_sums(ctx, SimpleNamespace(role="confirm", out=str(mf)))       # fixed: no crash
    assert man["arms"] == ["ppo"] and man["controls_not_trained"] == ["random"]
    assert sorted(man["runs"]) == [PR.run_id("ppo", s, "confirm") for s in PR.SMOKE_CONFIRM_SEEDS]
    old = repo / "checkpoints-confirm-old.json"                   # a manifest that still names the control
    old.write_text(json.dumps(dict(man, arms=["ppo", "random"])))
    _git(repo, "add", mf.name, old.name)
    _git(repo, "commit", "-qm", "confirm manifests")
    for f in (mf, old):                                         # the mint's check expects the ppo runs only
        assert SEAL.check_checkpoint_manifest(f, repo, "confirm", root, ctx.experiment_id, True)["runs"] == 2
    only = repo / "checkpoints-confirm-controls.json"
    only.write_text(json.dumps(dict(man, arms=["random"], runs={})))
    _git(repo, "add", only.name)
    _git(repo, "commit", "-qm", "control only")
    with pytest.raises(SEAL.SealError, match="no training arm"):
        SEAL.check_checkpoint_manifest(only, repo, "confirm", root, ctx.experiment_id, True)
    # the O8 trip-wire: random VERIFIED again at g0 on the confirmation block -> INVALID, no verified record
    F, frec = D.load_blocks(D.Ctx(True, run), "confirm", True)[0]["Fc-intake"]
    fp = DM.fingerprint(frec[0])
    res = {"verdict": "VERIFIED", "checks": {c: {"status": "PASS"} for c in ("novelty", "reproducibility",
                                                                            "intervention", "generalization",
                                                                            "attribution", "utility")},
           "protocol_sha256": "x" * 64, "disc_protocol_sha256": PR.DISC_D3_V3_SHA256, "scores": {}}
    infos = {s: {"sha256": "c" * 64, "transitions": 0} for s in PR.SMOKE_CONFIRM_SEEDS}
    ctx.paths()["scores"].mkdir(parents=True)
    out = D.register_claim(ctx, "random", "confirm", "intake", 0, res, infos, F, fp, "commit", 0)
    assert "verified_records" not in out and out["instrument_failure"]["verdict"] == "INVALID"
    reg = D.registry(ctx)
    assert reg.verified() == [] and reg.outcome_of(out["discovery_id"])["verification_status"] == "inconclusive"
    assert json.loads((ctx.paths()["scores"] / "INVALID-intake.json").read_text())["arm"] == "random"
    with pytest.raises(RuntimeError, match="control"):
        D.register_confirmed(ctx, "random", "intake", 0, res, fp, "commit", F)


def test_registered_mode_refuses_test_configuration_overrides(tmp_path):
    """D6-111 item 8 (REV_PHASE3_FINAL D5): --n / --types on a registered mint or pool, `score --dev` and
    `contrast --m-star` are smoke-only (stand-in real root; nothing is minted, scored or written)."""
    for argv in (["mint", "--role", "eval", "--n", "4"], ["mint", "--role", "eval", "--types", "intake"],
                 ["build-train-pool", "--n", "10"]):
        with pytest.raises(SystemExit, match="smoke only"):
            SEAL.main(argv)
    root = tmp_path / "registered"
    with pytest.raises(G.RefusedError, match="smoke runs only"):
        D.main(["--root", str(root), "score", "--arm", "ppo", "--dev"])
    with pytest.raises(G.RefusedError, match="smoke runs only"):
        D.main(["--root", str(root), "contrast", "--m-star", "0.1"])
    assert not (root / "evaluator" / "scores" / "contrast.json").exists()
    smoke = D.main(["--smoke", "--root", str(tmp_path / "smoke"), "--sealed-root", str(tmp_path / "smoke" / "sr"),
                    "contrast", "--m-star", "0.1"])                       # smoke: allowed (and recorded)
    assert smoke["m_star"] == 0.1


def test_cam_resume_states_between_claim_checkpoints_change_nothing_and_bound_a_crash(run, monkeypatch):
    """D6-111 item 8: CAM writes a pruned resume state every CAM_RESUME_EVERY transitions between claim checkpoints
    (smoke: 500). The kept claim checkpoints are bit-identical to a run without them, no resume state survives the
    run (disk unchanged), and a crash late in the run resumes from the last resume state, not the last claim
    checkpoint."""
    import shutil
    root = Path(run).parent / "p3resume-cam"
    root.mkdir(exist_ok=True)
    for d in ("pools", "evaluator"):
        shutil.copytree(Path(run) / d, root / d, dirs_exist_ok=True)
    monkeypatch.setitem(D.SMOKE, "cam_resume_every", 500)
    ctx = D.Ctx(True, root)
    assert ctx.resume_marks("cam", 3000) == (500, 1500, 2000, 2500) and ctx.resume_marks("ppo", 3000) == ()
    assert D.Ctx(False, root).resume_marks("cam", PR.B_COMMON)[:3] == (250_000, 500_000, 750_000)
    assert 1_000_000 not in D.Ctx(False, root).resume_marks("cam", PR.B_COMMON)
    _main(root, "train", "--arm", "cam", "--seed", "950", "--role", "primary")
    st, base = _state(root, "cam-s950"), _state(run, "cam-s950")

    def claims(x):
        return {c["agent_environment_transitions"]: c["checkpoint_sha256"] for c in x["checkpoints"]
                if any(t in ctx.grid for t in c["targets"])}
    assert claims(st) == claims(base) and len(claims(st)) == len(ctx.grid)
    res = [c for c in st["checkpoints"] if any(str(t).startswith("resume@") for t in c["targets"])]
    assert len(res) >= 3 and not any(Path(c["path"]).exists() for c in res)
    assert {c["path"] for c in res} <= {d["path"] for d in st["deleted_checkpoints"]}
    on_disk = sorted((root / "runs" / "cam-s950" / "checkpoints").glob("ckpt-*"))
    assert len(on_disk) == len(ctx.grid)
    # a crash after the 2500 mark: the run resumes from that resume state
    H = D.make_harness_class

    def crashing(base_cls):
        cls = H(base_cls)
        real = cls._advance

        def adv(self):
            if self.ledger.run.agent_environment_transitions >= 2700 and not getattr(cls, "_crashed", False):
                cls._crashed = True
                raise RuntimeError("injected crash")
            return real(self)
        cls._advance = adv
        return cls
    monkeypatch.setattr(D, "make_harness_class", crashing)
    with pytest.raises(RuntimeError, match="injected"):
        _main(root, "train", "--arm", "cam", "--seed", "951", "--role", "primary")
    st2 = _state(root, "cam-s951")
    last = st2["latest_checkpoint"]
    assert st2["status"] == "failed" and any(str(t).startswith("resume@2") for t in last["targets"])
    assert last["agent_environment_transitions"] >= 2000 and Path(last["path"]).exists()
    monkeypatch.setattr(D, "make_harness_class", H)
    _main(root, "train", "--arm", "cam", "--seed", "951", "--role", "primary", "--resume")
    st3 = _state(root, "cam-s951")
    assert st3["status"] == "completed" and st3["segments"][-1]["start_transitions"] == \
        last["agent_environment_transitions"]
    assert all(any(t in c["targets"] for c in st3["checkpoints"] if Path(c["path"] or "").exists()) for t in ctx.grid)


def test_o2_equivalence_records_its_provenance_and_stays_outside_the_pinned_trees(tmp_path):
    """D6-111 R5 (REV_PHASE3_FINAL D3): the evidence names the commit, a clean worktree, the src / experiments tree
    hashes, protocol_sha256 and the learner-process schema hash; outputs inside the pinned trees are refused; the
    summary is registration-grade only for a clean, complete, all-equivalent run of ONE commit, with SHA256SUMS."""
    import o2_equivalence as OE
    from crucible6.learners import remote_host as RH
    from crucible6.learners import remote_protocol as RP
    git = lambda *a: _git(C6.parent, *a).stdout.strip()                       # noqa: E731
    prov = OE.provenance()
    assert prov["commit"] == git("rev-parse", "HEAD")
    assert prov["trees"] == {"crucible6/src": git("rev-parse", "HEAD:crucible6/src"),
                             "crucible6/experiments": git("rev-parse", "HEAD:crucible6/experiments")}
    assert prov["protocol_sha256"] == PR.protocol_sha256()
    assert prov["learner_process_schema_sha256"] == RP.schema_sha256()
    assert prov["clean"] == (git("status", "--porcelain", "--untracked-files=all") == "")
    assert set(RH.SECCOMP_SYSV) <= set(prov["seccomp_deny"])
    for bad in (C6 / "experiments" / "discovery" / "phase3" / "results" / "o2", C6 / "src", C6 / "src" / "x"):
        with pytest.raises(SystemExit, match="pinned tree"):
            OE.check_out_dir(bad)
    OE.check_out_dir(tmp_path / "evidence")
    assert PR.O2_EVIDENCE_ROOT.startswith("/workspace/crucible6-runs/") and "agentrs" not in PR.O2_EVIDENCE_ROOT
    out = tmp_path / "evidence"
    out.mkdir()
    (out / "provenance.json").write_text(json.dumps(dict(prov, clean=True, clean_at_end=True)))
    pv = {"commit": prov["commit"], "clean": True}
    for n in OE.CONFIGS:
        (out / f"{n}.json").write_text(json.dumps({
            "config": n, "bit_equivalent": True, "in_process": {"verdict": "REJECTED", "wall_s": 1.0,
                                                                "rollouts": {"rollouts": 2}},
            "o2": {"wall_s": 1.0}, "episodes": {"episodes": 2, "n_mismatches": 0}, "checks": {}, "provenance": pv}))
    for n in OE.SCALE:
        (out / f"{n}.json").write_text(json.dumps({"unit": n, "actors": 1, "T": 1, "provenance": pv, "rows": [
            {"measure": {"identical": True, "in_process_s": 1.0, "o2_s": 1.0}}]}))
    s = OE.summary(out)
    assert s["complete"] and s["all_bit_equivalent"] and s["one_commit"] and s["registration_grade"]
    sums = (out / "SHA256SUMS").read_bytes()
    assert s["SHA256SUMS_sha256"] == __import__("hashlib").sha256(sums).hexdigest() and b"summary.json" in sums
    first = out / f"{next(iter(OE.CONFIGS))}.json"
    first.write_text(first.read_text().replace(prov["commit"], "0" * 40))
    assert not OE.summary(out)["registration_grade"]                    # evidence of two commits never qualifies


def test_resume_attempts_are_counted_and_an_incomplete_run_is_never_resumed_and_scored_descriptively(run, monkeypatch):
    """Lead ruling D6-111 (round 4): resume attempts are counted in the run state (a crash counts; a signal or a
    vanished process is infrastructure and does not); `mark-incomplete` refuses below three failed resumes from the
    last kept checkpoint (unless the reason declares an unrecoverable error) and while the run's lock is held; the
    declaration is an append-only, hash-chained ledger line; the run is never resumed or replaced; its kept
    checkpoints are scored descriptively only (no registry record, never a first VERIFIED claim, flagged tables)."""
    import shutil
    root = Path(run).parent / "p3incomplete"
    root.mkdir(exist_ok=True)
    for d in ("pools", "evaluator"):
        shutil.copytree(Path(run) / d, root / d, dirs_exist_ok=True)
    shutil.copytree(Path(run) / "runs" / "ppo-s950", root / "runs" / "ppo-s950", dirs_exist_ok=True)
    for d in ("registry", "scores", "tables"):                         # nothing scored in this root yet
        shutil.rmtree(root / "evaluator" / d, ignore_errors=True)
    rid = "ppo-s951"
    _main(root, "train", "--arm", "ppo", "--seed", "951", "--role", "primary", "--soft-wall-s", "0")
    H = D.make_harness_class

    def failing(exc):
        def make(base):
            cls = H(base)

            def adv(self):
                raise exc
            cls._advance = adv
            return cls
        return make
    resume = ("train", "--arm", "ppo", "--seed", "951", "--role", "primary", "--resume")
    monkeypatch.setattr(D, "make_harness_class", failing(SystemExit("SIGTERM (host)")))
    with pytest.raises(SystemExit):
        _main(root, *resume)
    st = _state(root, rid)
    assert st["resume_attempts"][-1]["outcome"] == "failed:timeout" and not st["resume_attempts"][-1]["counts"]
    assert st["failed_resumes_from_last_checkpoint"] == 0
    monkeypatch.setattr(D, "make_harness_class", failing(RuntimeError("injected crash")))
    for _ in range(2):
        with pytest.raises(RuntimeError, match="injected"):
            _main(root, *resume)
    st = _state(root, rid)
    assert [a["outcome"] for a in st["resume_attempts"]] == ["failed:timeout", "failed:crash", "failed:crash"]
    assert st["failed_resumes_from_last_checkpoint"] == 2 and all(
        a["from_transitions"] == st["latest_checkpoint"]["agent_environment_transitions"] for a in st["resume_attempts"])
    mark = ("mark-incomplete", "--run", rid, "--reason", "keeps crashing in the learner update")
    with pytest.raises(G.RefusedError, match="2 counted failed resume"):
        _main(root, *mark)
    # a process that vanished without a failure record (host): closed as interrupted, not counted
    stf = root / "runs" / rid / "state.json"
    s2 = json.loads(stf.read_text())
    s2["resume_attempts"].append({"attempt": 4, "pid": 1, "outcome": "running", "counts": False,
                                  "from_transitions": s2["latest_checkpoint"]["agent_environment_transitions"]})
    stf.write_text(json.dumps(s2))
    with pytest.raises(RuntimeError, match="injected"):
        _main(root, *resume)
    st = _state(root, rid)
    assert [a["outcome"] for a in st["resume_attempts"]][-2:] == ["interrupted", "failed:crash"]
    assert st["failed_resumes_from_last_checkpoint"] == 3
    monkeypatch.setattr(D, "make_harness_class", H)
    fd = G.hold_training_lock(root / "runs" / rid, "primary", True)      # still training: refused
    try:
        with pytest.raises(G.RefusedError, match="training lock is held"):
            _main(root, *mark)
    finally:
        G.release_training_lock(fd)
    assert not (root / G.INCOMPLETE_LEDGER).exists()
    rec = _main(root, *mark)
    assert rec["grounds"].startswith("3 failed resume") and rec["prev_sha256"] is None and rec["commit"]
    assert rec["reason"] == "keeps crashing in the learner update" and len(rec["resume_attempts"]) == 5
    assert _state(root, rid)["status"] == "incomplete" and set(G.incomplete_runs(root)) == {rid}
    with pytest.raises(G.RefusedError, match="INCOMPLETE"):
        _main(root, *resume)                                             # never resumed
    with pytest.raises(G.RefusedError, match="INCOMPLETE"):
        _main(root, "train", "--arm", "ppo", "--seed", "951", "--role", "primary")   # never replaced
    with pytest.raises(G.RefusedError, match="INCOMPLETE"):
        _main(root, *mark)                                               # declared once
    led = root / G.INCOMPLETE_LEDGER                                    # append-only and hash-chained
    second = G.append_incomplete(root, {"run_id": "wm_dreamer-s950", "reason": "unrecoverable: test"})
    assert second["prev_sha256"] == G.incomplete_runs(root)[rid]["line_sha256"]
    raw = led.read_bytes()
    led.write_bytes(raw.replace(b"keeps crashing", b"keeps crashinG"))
    with pytest.raises(G.RefusedError, match="hash chain"):
        G.incomplete_runs(root)
    led.write_bytes(raw)
    # scored descriptively only: ppo-s951 kept only its initial checkpoint, so each claim uses seed 950
    out = _main(root, "score", "--arm", "ppo", "--role", "primary", "--dev", "--types", "intake")
    for r in out["rows"]:
        assert r["descriptive_only"] and r["incomplete_runs"] == [rid] and r["seeds_scored"] == [950]
        assert r["registry"]["written"] is False
        z = np.load(root / "evaluator" / "tables" / f"ppo-primary-intake-{r['g']}.npz")
        assert bool(z["descriptive_only"]) and list(z["seeds"]) == [950]
    assert D.registry(D.Ctx(True, root)).candidates() == []
    f = root / "evaluator" / "scores" / "d3-ppo-primary-intake.json"
    sc = json.loads(f.read_text())
    sc["rows"][0]["verdict"] = "VERIFIED"
    f.write_text(json.dumps(sc))
    assert D.first_verified(D.Ctx(True, root)) == {}                    # never a first VERIFIED claim
    assert CT.load_tables(root / "evaluator" / "tables", "ppo", "intake", D.SMOKE["grid"])["descriptive_only"]


def test_mark_incomplete_for_an_unrecoverable_error_and_the_mint_accepts_the_declared_run(tmp_path):
    """D6-111: an unrecoverable error is declared by the lead's reason ('unrecoverable: ...'); a finished run cannot
    be declared; the mint's manifest check accepts a declared INCOMPLETE run as ended and refuses an 'incomplete'
    state that the ledger does not declare."""
    root = tmp_path / "p3"
    ctx = D.Ctx(True, root, root / "sealed-standin")
    _fake_runs(root, "primary")
    rid = PR.run_id("cam", PR.SMOKE_PRIMARY_SEEDS[1], "primary")
    stf = root / "runs" / rid / "state.json"
    st = json.loads(stf.read_text())
    st.update(status="failed", role="primary", arm="cam", seed=PR.SMOKE_PRIMARY_SEEDS[1],
              latest_checkpoint={"agent_environment_transitions": 1000, **st["checkpoints"][0]})
    stf.write_text(json.dumps(st))
    A = type("A", (), {})
    a = A()
    a.run, a.reason = rid, "learner update diverges"
    with pytest.raises(G.RefusedError, match="unrecoverable"):
        D.cmd_mark_incomplete(ctx, a)
    a.reason = "unrecoverable: the checkpoint at 1e3 is corrupt on disk and cannot be reproduced"
    rec = D.cmd_mark_incomplete(ctx, a)
    assert rec["grounds"].startswith("an unrecoverable error") and rec["failed_resumes_from_last_checkpoint"] == 0
    done = A()
    done.run, done.reason = PR.run_id("ppo", PR.SMOKE_PRIMARY_SEEDS[0], "primary"), "unrecoverable: x"
    s0 = root / "runs" / done.run / "state.json"
    s0.write_text(json.dumps(dict(json.loads(s0.read_text()), role="primary", arm="ppo", seed=950)))
    with pytest.raises(G.RefusedError, match="has ended"):
        D.cmd_mark_incomplete(ctx, done)
    repo = tmp_path / "repo"
    repo.mkdir()
    for c in (("init", "-q"), ("config", "user.email", "t@example.invalid"), ("config", "user.name", "t")):
        _git(repo, *c)
    mf = repo / "checkpoints-primary.json"
    man = D.cmd_sums(ctx, type("S", (), {"role": "primary", "out": str(mf)})())
    assert man["incomplete"] == [rid] and man["runs"][rid]["status"] == "incomplete"
    _git(repo, "add", mf.name)
    _git(repo, "commit", "-qm", "m")
    ck = SEAL.check_checkpoint_manifest(mf, repo, "eval", root, ctx.experiment_id, True)
    assert ck["incomplete_runs"] == [rid] and ck["runs"] == len(PR.LEARNING_ARMS) * 2
    (root / G.INCOMPLETE_LEDGER).unlink()                               # an 'incomplete' state nobody declared
    with pytest.raises(SEAL.SealError, match="has not ended"):
        SEAL.check_checkpoint_manifest(mf, repo, "eval", root, ctx.experiment_id, True)


def test_the_confirm_mint_needs_a_verified_eval_receipt_and_exactly_the_plans_arms(tmp_path):
    """REV_PHASE3_FINAL D5 (lead, round 4): `mint --role confirm` refuses, before anything is written, without the
    eval receipt, when the eval blocks do not verify, without a confirm plan, with a plan for other seeds, and when
    the manifest's arms are not exactly the plan's; with all of them it mints."""
    root, runs, exp = tmp_path / "sealed-standin", tmp_path / "runs-root", PR.SMOKE_EXPERIMENT_ID
    SEAL.init_salts(root, exp)
    sd = G.sealed_dir(root, exp)
    SEAL.build_train_pool(root, runs, exp, n=5)
    repo = tmp_path / "repo"
    repo.mkdir()
    for c in (("init", "-q"), ("config", "user.email", "t@example.invalid"), ("config", "user.name", "t")):
        _git(repo, *c)
    ctx = D.Ctx(True, runs, root)
    _fake_runs(runs, "primary")
    mp = repo / "checkpoints-primary.json"
    D.cmd_sums(ctx, type("S", (), {"role": "primary", "out": str(mp)})())
    plan = {"schema": "crucible6/phase3-confirm-plan/v1", "experiment_id": exp, "seeds": list(PR.SMOKE_CONFIRM_SEEDS),
            "arms": {"ppo": {"types": {"intake": 1000}, "checkpoints": [1000], "budget": 1000, "training": True},
                     "random": {"types": {"intake": 0}, "checkpoints": [0], "budget": 0, "training": False}}}
    pf = runs / "plans" / "confirm-plan.json"
    pf.parent.mkdir(parents=True, exist_ok=True)
    pf.write_text(json.dumps(plan))
    _fake_runs(runs, "confirm", arms=("ppo",))
    mc = repo / "checkpoints-confirm.json"
    D.cmd_sums(ctx, type("S", (), {"role": "confirm", "out": str(mc)})())
    _git(repo, "add", mp.name, mc.name)
    _git(repo, "commit", "-qm", "manifests")
    kw = dict(experiment_id=exp, n=2, types=("intake",), smoke=True)

    def refused(match):
        with pytest.raises(SEAL.SealError, match=match):
            SEAL.mint(root, "confirm", runs, mc, repo, **kw)
        assert not (sd / "confirm").exists() or not any((sd / "confirm").iterdir())
    refused("no eval mint receipt")
    SEAL.mint(root, "eval", runs, mp, repo, **kw)
    f = sd / "eval" / "sets" / "F-intake.npz"
    good = f.read_bytes()
    f.write_bytes(good[:-1] + bytes([good[-1] ^ 1]))
    refused("eval receipt does not verify")
    f.write_bytes(good)
    pf.unlink()
    refused("no confirm plan")
    pf.write_text(json.dumps(dict(plan, seeds=list(PR.CONFIRM_SEEDS))))
    refused("other seeds")
    pf.write_text(json.dumps(dict(plan, arms=dict(plan["arms"], cam=dict(plan["arms"]["ppo"])))))
    refused("not exactly the confirm plan")
    pf.write_text(json.dumps(dict(plan, arms={"ppo": plan["arms"]["ppo"]})))
    refused("not exactly the confirm plan")                    # the manifest records a control the plan lacks
    pf.write_text(json.dumps(plan))
    rec = SEAL.mint(root, "confirm", runs, mc, repo, **kw)
    assert set(rec["sets"]) == {"Fc-intake", "Nc-intake"} and (sd / "confirm" / "receipt.json").exists()


def test_d1_d2_are_cut_and_never_invoked():
    src = (P3 / "phase3_driver.py").read_text()
    assert "capability_scoring" not in src and "predictive" not in src and "predict_action_effect" not in src
    assert PR.declaration()["d1_d2"].startswith("CUT")


def test_compute_view_reads_the_run_records(run):
    out = _main(run, "compute-view")
    rows = out["ppo-s950"]["checkpoints"]
    assert rows and rows[0]["transitions"] == 0 and out["ppo-s950"]["chain_errors"] == 0
    assert all(b["cpu_hours"] >= a["cpu_hours"] and b["transitions"] >= a["transitions"] for a, b in zip(rows,
                                                                                                         rows[1:]))
    assert rows[-1]["training_flops"] is not None



# ------------------------------------------------------------------------------------------------ D6-109 seed-level rule
def test_seed_permutation_definitions_pinned_on_hand_made_seeds():
    """D6-109, on hand-made per-seed values (this transcription; WS-STAT's v3 fixtures will cross-check it)."""
    c = CT.SeedComparison([1.0, 2.0, 3.0], [0.0, 0.0, 0.0])
    assert c.M.shape == (20, 6) and CT.splits(6, 6).shape == (924, 12) and CT.splits(5, 5).shape == (252, 10)
    assert c.p_two() == 2 / 20                         # only the observed split and its mirror reach |T| >= 2
    assert c.p_le(0.0) == 1 / 20 and c.p_ge(0.0) == 20 / 20
    assert c.p_le(2.0) == 14 / 20 == c.p_ge(2.0)       # shifted by the observed difference: no evidence either way
    assert c.detects("cam") == {"passes": False, "sign_flip_p": 1 / 8}   # 2^3 patterns: min p 1/8 > 0.05
    six = CT.SeedComparison([0.30, 0.31, 0.29, 0.32, 0.30, 0.28], [0.01, 0.02, 0.0, 0.01, 0.03, 0.02])
    assert six.p_two() == 2 / 924 and six.detects("cam")["sign_flip_p"] == 1 / 64
    lo, hi = six.ci(2.5, 97.5)
    est = float(np.mean(six.a) - np.mean(six.b))
    assert 0 < lo < est < hi                            # the agreement interval: on the positive side
    assert six.p_two(lo - 1e-6) < 0.05 <= six.p_two(est)
    eq = CT.SeedComparison([0.20, 0.21, 0.19, 0.20, 0.22, 0.18], [0.20, 0.19, 0.21, 0.20, 0.18, 0.22])
    p_tost = max(eq.p_le(-0.05), eq.p_ge(0.05))
    assert p_tost == 1 / 924                            # equal arms, shifted by +-0.05: the observed split is extreme
    tiny = CT.SeedComparison([0.3, 0.3], [0.0, 0.0])    # S = 2: 6 splits, never significant, interval unbounded
    assert tiny.p_two() == 2 / 6 and tiny.ci(2.5, 97.5) == [-np.inf, np.inf]


def _seed_case(cam_gain, x_gain, cam_noise=0.0, x_noise=0.0, S=6, W=8, base=0.02, seed=0, K=4):
    rng = np.random.default_rng(seed)

    def arm(gain, noise):
        y0 = np.full((S, W), base)
        y = np.stack([y0 + gain[k] + noise * rng.standard_normal((S, 1)) + 0.0 * rng.standard_normal((S, W))
                      for k in range(K)])
        return np.concatenate([y0[..., None], np.moveaxis(y, 0, -1)], axis=-1)      # [S, W, 1 + K]
    return arm(cam_gain, cam_noise), arm(x_gain, x_noise)


def test_seed_level_rule_verdicts_floor_and_reported_spread():
    """D6-109 decision on synthetic per-seed curves: FASTER without the seed rule, the agreement condition, the
    sign-flip floor against m*, NO DIFFERENT through the checkpoint TOSTs, per-seed spread with every verdict."""
    m = 0.15
    cam, ppo = _seed_case((0.2, 0.3, 0.35, 0.4), (0.0, 0.0, 0.0, 0.0), cam_noise=0.01, x_noise=0.005, seed=1)
    _, icm = _seed_case((0, 0, 0, 0), (0.2, 0.3, 0.35, 0.4), x_noise=0.01, seed=2)
    _, wm = _seed_case((0, 0, 0, 0), (0.2, 0.3, 0.35, 0.4), x_noise=0.01, seed=3)
    out = CT.evaluate_family({"intake": {"cam": cam, "ppo": ppo, "ppo_icm": icm, "wm_dreamer": wm}}, m)
    r = out["intake/cam-vs-ppo"]
    assert r["verdict"] == "FASTER" and r["p_two"] == 2 / 924 and r["agreement_lo"] > 0
    assert r["p_two_holm"] == 3 * 2 / 924 and "ci95_lo" not in r and "k1:cam_lo" not in r
    assert len(r["per_seed"]["cam"]["auc"]["per_seed"]) == 6 and r["per_seed"]["cam"]["auc"]["sd"] > 0
    assert r["learns_cam"] and not r["learns_x"] and r["k1:cam_signflip_p"] == 1 / 64
    for k in ("intake/cam-vs-ppo_icm", "intake/cam-vs-wm_dreamer"):
        assert out[k]["verdict"] in ("NO DIFFERENT", "FASTER (within the equivalence margin)",
                                     "SLOWER (within the equivalence margin)") or out[k]["verdict"].startswith("NO")
    # floor: a positive gain on every seed (sign-flip passes) but below m* -> not detectable; neither -> NOT ANSWERED
    c2, p2 = _seed_case((0.05, 0.06, 0.07, 0.08), (0.0, 0.0, 0.0, 0.0), cam_noise=0.002, x_noise=0.002, seed=4)
    o2 = CT.evaluate_family({"thermal": {"cam": c2, "ppo": p2}}, m)["thermal/cam-vs-ppo"]
    assert o2["verdict"] == "NOT_ANSWERED" and o2["k1:cam_signflip_p"] == 1 / 64 and not o2["learns_cam"]
    # a large mean gain carried by mixed-sign seeds fails the sign-flip test -> not detectable either
    c3, p3 = _seed_case((0.2, 0.2, 0.2, 0.2), (0, 0, 0, 0), seed=5)
    c3[:3, :, 1:] -= 0.35                                 # three seeds now lose 0.15, three gain 0.2
    o3 = CT.evaluate_family({"mixing": {"cam": c3, "ppo": p3}}, m)["mixing/cam-vs-ppo"]
    assert not o3["learns_cam"] and o3["verdict"] == "NOT_ANSWERED"
    # a late-only difference: the AUC TOST passes, the 3e6 TOST does not -> never NO DIFFERENT
    c4, p4 = _seed_case((0.2, 0.2, 0.2, 0.33), (0.2, 0.2, 0.2, 0.2), cam_noise=0.002, x_noise=0.002, seed=6)
    o4 = CT.evaluate_family({"ignition": {"cam": c4, "ppo": p4}}, m)["ignition/cam-vs-ppo"]
    assert o4["auc:p_tost"] < 0.05 and o4["k4:p_tost"] > 0.05 and "NO" not in o4["verdict"]


def test_seed_rule_is_dropped_under_d6_109():
    """FASTER with CAM above X's mean on only 3 of 6 seeds: the r2 rule refused it, D6-109 does not."""
    c = {"agreement_interval": [0.01, 0.2], "floor": {"at_floor": False},
         "seed_rule": {"applies": False, "cam_seeds_above_x": 3, "x_seeds_above_cam": 0, "required_cam": 5,
                       "required_x": 5}}
    assert CT.verdict(c, 0.01, 0.9) == "FASTER"
    c["seed_rule"]["applies"] = True
    assert CT.verdict(c, 0.01, 0.9) == "INCONCLUSIVE"
    c2 = {"agreement_interval": [-0.01, 0.2], "floor": {"at_floor": False}, "seed_rule": {"applies": False}}
    assert CT.verdict(c2, 0.001, 0.9) == "INCONCLUSIVE"     # the agreement condition binds (strict)



# ------------------------------------------------------------------------------------------------ D6-110
def test_m_star_is_the_measured_table_and_missing_is_an_error():
    assert PR.M_STAR_BY_TYPE == {"intake": 0.233, "thermal": 0.162, "ignition": 0.165, "mixing": 0.225,
                                 "catalysis": 0.216}
    assert not hasattr(PR, "M_STAR_PROVISIONAL")
    assert PR.m_star("thermal") == 0.162 and PR.m_star("intake", 0.3) == 0.3
    with pytest.raises(KeyError, match="no m"):
        PR.m_star("intake", {"thermal": 0.2})
    cam, ppo = _seed_case((0.3, 0.3, 0.3, 0.3), (0, 0, 0, 0), cam_noise=0.01, seed=7)
    with pytest.raises(KeyError):
        CT.evaluate_family({"intake": {"cam": cam, "ppo": ppo}}, {"thermal": 0.2})


def test_claim_type_and_raw_seed_values_never_change_a_verdict():
    """D6-111 R1/R2: no shape label; every answered record carries `claim_type` (FASTER / SLOWER: distributional,
    direction by mean difference) and each arm's six per-seed AUC gains with their SD and range (raw). The code path
    is additive: verdicts and every other field are identical without it."""
    cam, ppo = _seed_case((0.3, 0.35, 0.4, 0.4), (0, 0, 0, 0), cam_noise=0.03, x_noise=0.01, seed=8)
    icm = cam.copy()
    icm[..., 1:] += 0.01
    _, wm = _seed_case((0, 0, 0, 0), (0.5, 0.55, 0.6, 0.6), x_noise=0.005, seed=10)
    y = {"intake": {"cam": cam, "ppo": ppo, "ppo_icm": icm, "wm_dreamer": wm}}
    a = CT.evaluate_family(y, PR.M_STAR_BY_TYPE, label=False)
    b = CT.evaluate_family(y, PR.M_STAR_BY_TYPE, label=True)
    assert b["intake/cam-vs-ppo"]["verdict"] == "FASTER" and b["intake/cam-vs-wm_dreamer"]["verdict"] == "SLOWER"
    for k in a:
        assert a[k]["verdict"] == b[k]["verdict"]
        assert {f: v for f, v in b[k].items() if f not in ("claim_type", "seed_auc_gain", "directional_claim")} == a[k]
        r = b[k]
        assert not {"shape_sensitive", "degenerate_spread", "spread_ratio"} & set(r)
        assert r["claim_type"] == PR.CLAIM_TYPE[{v: t for t, v in CT.VERDICT_CODE.items()}[r["verdict"]]]
        for arm, arr in (("cam", cam), ("x", {"ppo": ppo, "ppo_icm": icm, "wm_dreamer": wm}[k.split("-vs-")[1]])):
            v = r["seed_auc_gain"][arm]
            exp = [math.fsum(w * (arr[s, :, j + 1] - arr[s, :, 0]).mean() for j, w in enumerate(PR.LAMBDA))
                   for s in range(6)]
            assert len(v["per_seed"]) == 6 and np.allclose(v["per_seed"], exp, rtol=0, atol=1e-12)
            assert v["sd"] == float(np.std(v["per_seed"], ddof=1)) and v["range"] == v["max"] - v["min"]
    for k in ("intake/cam-vs-ppo", "intake/cam-vs-wm_dreamer"):
        assert b[k]["claim_type"] == "distributional, direction by mean difference"
        assert b[k]["directional_claim"] == PR.DIRECTIONAL_CLAIM
    assert "directional_claim" not in b["intake/cam-vs-ppo_icm"]
    import tempfile
    with tempfile.TemporaryDirectory() as d:          # the same through analyse (the driver's contrast command)
        for arm, arr in (("cam", cam), ("ppo", ppo)):
            for k, g in enumerate(PR.CLAIM_GRID):
                np.savez(Path(d) / f"{arm}-primary-intake-{g}.npz", y_k=arr[..., k + 1], y_0=arr[..., 0],
                         y_random=arr[..., 0], seeds=np.arange(50, 56))
        kw = dict(types=("intake",), seeds=tuple(range(50, 56)), competitors=("ppo",))
        x1 = CT.analyse(d, PR.SMOKE_EXPERIMENT_ID, label=False, **kw)["contrasts"]["intake|ppo"]
        x2 = CT.analyse(d, PR.SMOKE_EXPERIMENT_ID, label=True, **kw)["contrasts"]["intake|ppo"]
        assert x1["verdict"] == x2["verdict"] == "FASTER" and "claim_type" not in x1
        assert x2["claim_type"] == "distributional, direction by mean difference"
        assert x2["seed_auc_gain"]["cam"]["per_seed"] == x2["per_seed"]["cam"]["auc"]["per_seed"]
        assert "shape_sensitive" not in x2 and "bootstrap" not in CT.analyse(d, PR.SMOKE_EXPERIMENT_ID, **kw)


def test_an_incomplete_or_missing_family_member_counts_as_p_one_in_holm(tmp_path):
    """D6-111 R6: an INCOMPLETE member (a declared seed missing) or a missing member (no tables) enters its family's
    Holm with p = 1, for p_two and p_ND: the family stays Holm-3 (F1), never shrinks to the members present."""
    from crucible6.evalx.l1a2 import holm
    seeds = tuple(range(50, 56))
    cam, ppo = _seed_case((0.3, 0.35, 0.4, 0.4), (0, 0, 0, 0), cam_noise=0.03, x_noise=0.01, seed=12)
    _, wm = _seed_case((0, 0, 0, 0), (0.3, 0.35, 0.4, 0.4), x_noise=0.03, seed=13)

    def save(arm, arr, sd=seeds):
        for k, g in enumerate(PR.CLAIM_GRID):
            np.savez(tmp_path / f"{arm}-primary-intake-{g}.npz", y_k=arr[..., k + 1], y_0=arr[..., 0],
                     y_random=arr[..., 0], seeds=np.asarray(sd))
    save("cam", cam)
    save("ppo", ppo)
    save("wm_dreamer", wm[:5], seeds[:5])                 # INCOMPLETE: seed 55 missing; ppo_icm: no tables at all
    out = CT.analyse(tmp_path, PR.SMOKE_EXPERIMENT_ID, types=("intake",), seeds=seeds)
    f1, c = out["families"]["F1"], out["contrasts"]
    assert f1["members"] == ["intake|ppo", "intake|wm_dreamer", "intake|ppo_icm"]
    assert f1["answered"] == ["intake|ppo"] and f1["missing_or_incomplete"] == ["intake|wm_dreamer", "intake|ppo_icm"]
    assert c["intake|wm_dreamer"]["verdict"] == "INCOMPLETE" and out["missing"] == ["ppo_icm/intake"]
    p = c["intake|ppo"]["p_two"]
    assert c["intake|ppo"]["p_two_holm"] == holm({"a": p, "b": 1.0, "c": 1.0}, PR.ALPHA)["a"][0] == min(1.0, 3 * p)
    assert c["intake|ppo"]["p_nd_holm"] == min(1.0, 3 * c["intake|ppo"]["p_nd"])
    assert f1["holm_missing_member_p"] == PR.HOLM_MISSING == 1.0
    # the same through the cross-test API with the family's declared members
    y = {"intake": {"cam": cam, "ppo": ppo}}
    keys = ["intake/cam-vs-ppo", "intake/cam-vs-ppo_icm", "intake/cam-vs-wm_dreamer"]
    r = CT.evaluate_family(y, PR.M_STAR_BY_TYPE, declared=keys)
    assert r["intake/cam-vs-ppo"]["p_two_holm"] == min(1.0, 3 * r["intake/cam-vs-ppo"]["p_two"])
    assert r["intake/cam-vs-wm_dreamer"]["verdict"] == "INCOMPLETE"
    assert CT.evaluate_family(y, PR.M_STAR_BY_TYPE)["intake/cam-vs-ppo"]["p_two_holm"] == r["intake/cam-vs-ppo"]["p_two"]


def test_tau_is_descriptive_per_arm_and_per_seed():
    """Draft 1.5 (D6-111 R4): tau from the excess over random, per arm (mean over seeds) and per seed; no verdict,
    no bootstrap; NOT ESTIMABLE when both arms are censored."""
    S, W, K = 6, 4, 4
    yr = np.full((S, W), 0.01)
    gains = np.array([[0.05, 0.10, 0.30, 0.40]] * 3 + [[0.0, 0.0, 0.05, 0.10]] * 3)      # 3 seeds click, 3 do not
    y = np.stack([yr + gains[:, k][:, None] for k in range(K)])                       # [K, S, W]
    cam = {"y": y, "yr": yr, "y0": yr}
    x = {"y": np.stack([yr] * K), "yr": yr, "y0": yr}
    t = CT.tau_contrast(cam, x, 0.2, PR.CLAIM_GRID, 3e6)
    assert "verdict" not in t and t["descriptive"] and t["inference"].startswith("none")
    ps = t["cam"]["per_seed"]
    assert ps["censored"] == [False] * 3 + [True] * 3
    import math
    lg = [math.log10(g) for g in PR.CLAIM_GRID]
    assert abs(ps["L"][0] - (lg[1] + 0.5 * (lg[2] - lg[1]))) < 1e-12               # 0.10 -> 0.30 crosses 0.2 halfway
    assert np.allclose(t["cam"]["excess"], gains.mean(axis=0), rtol=0, atol=1e-15)
    assert t["x"]["censored"] and t["rho"] == t["cam"]["L"] - t["x"]["L"] < 0
    assert CT.tau_contrast(x, x, 0.2, PR.CLAIM_GRID, 3e6)["status"] == "NOT ESTIMABLE"


def test_protocol_declaration_carries_no_withdrawn_rule():
    """D6-111 R8: the declaration hashed into protocol_sha256 has no seed rule, tau equivalence, bootstrap or shape
    label; it states the claim types, the Holm treatment of a missing member and descriptive tau."""
    d = PR.declaration()
    assert not {"seed_rule", "equiv_decades", "bootstrap", "shape_ratio"} & set(d)
    for name in ("SEED_RULE", "EQUIV_DECADES", "BOOTSTRAP", "SHAPE_RATIO"):
        assert not hasattr(PR, name)
    assert d["holm_missing_member_p"] == 1.0 and d["claim_type"]["FASTER"].startswith("distributional")
    assert d["tau"].startswith("descriptive") and d["cam_resume_every"] == PR.CAM_RESUME_EVERY
    assert d["max_failed_resumes"] == G.MAX_FAILED_RESUMES == 3 and "never resumed or replaced" in d["incomplete_run"]
    assert "exactly the confirm plan" in d["confirm_mint"]
    assert "revision 4" in PR.__doc__
