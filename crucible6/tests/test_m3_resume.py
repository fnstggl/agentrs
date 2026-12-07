"""R2 crash resume (m3_resume, E12/v2 prerequisite) on a miniature job (tests/_e12_tiny_job.py) with the real trainer.

* SIGKILL at every write-protocol stage (m3_killhook), one invocation each, then re-invoke until complete: every
  COMPARED file is byte-identical to an uninterrupted reference. This is checked for the single-device and the
  2-device data-parallel trainer and with the count bonus.
* The hooks are inert: outputs are byte-identical with the hooks importable and env unset, with every hook call
  stubbed out, and with the kill variable set to a plan that never fires (so the variable never enters a compared
  file).
* Corruption: a truncated or byte-flipped newest state file and a torn commit record are detected, refused, set
  aside, and the run falls back and completes equal to the reference.
* Refusals: a different seed, count bonus or XLA flags exit 3 before any write (the directory is unchanged).
* A complete run re-invoked writes nothing. A non-R2 directory is refused. m3_pilot's legacy flag is renamed and
  --continue-finished refuses an unfinished run.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
JOB = ROOT / "tests" / "_e12_tiny_job.py"
sys.path.insert(0, str(ROOT / "scripts"))
import m3_resume as R  # noqa: E402

KILL = "CRUCIBLE6_E12V2_KILL"


def _env(devices=1, kill=None, extra_xla=""):
    e = {k: v for k, v in os.environ.items() if k not in (KILL, "XLA_FLAGS")}
    e.update(JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES="", PYTHONPATH=f"{ROOT / 'src'}:{ROOT / 'scripts'}")
    flags = (f"--xla_force_host_platform_device_count={devices} " if devices > 1 else "") + extra_xla
    if flags.strip():
        e["XLA_FLAGS"] = flags.strip()
    if kill:
        e[KILL] = kill
    return e


def job(out, *args, devices=1, kill=None, extra_xla="", timeout=600):
    r = subprocess.run([sys.executable, str(JOB), str(out), "--devices", str(devices), *args],
                       env=_env(devices, kill, extra_xla), capture_output=True, text=True, timeout=timeout)
    return r


def compared(d: Path) -> dict:
    return {n: (d / n).read_bytes() for n in R.compared_files(d)}


def tree(d: Path) -> dict:
    return {str(p.relative_to(d)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(d.rglob("*"))
            if p.is_file()}


def assert_same(ref: Path, run: Path):
    a, b = compared(ref), compared(run)
    assert sorted(a) == sorted(b), (sorted(set(a) ^ set(b)))
    for n in a:
        assert a[n] == b[n], n
    assert (run / "complete.json").exists()


STAGE_SEQUENCE = [("mid_update:4:0.5", True), ("curve_partial:1:0.4", True), ("curve_synced:1", True),
                  ("ckpt_partial:1:0.3", True), ("ckpt_renamed:1", True), ("ckpt_committed:1", True),
                  ("resume_loaded:1", True)]


@pytest.mark.parametrize("devices,extra", [(1, []), (2, []), (1, ["--count-bonus"])])
def test_every_kill_stage_resumes_to_the_reference(tmp_path, devices, extra):
    ref, run = tmp_path / "ref", tmp_path / "int"
    r = job(ref, *extra, devices=devices)
    assert r.returncode == 0, r.stderr[-3000:]
    seq = STAGE_SEQUENCE if devices == 1 and not extra else \
        [("ckpt_partial:1:0.5", True), ("ckpt_renamed:1", True), ("mid_update:4:0.5", True), ("resume_loaded:1", True)]
    for kill, must_land in seq:
        r = job(run, *extra, devices=devices, kill=kill)
        if must_land:
            assert r.returncode == -9, (kill, r.returncode, r.stderr[-2000:])
        assert not (run / "complete.json").exists()
    r = job(run, *extra, devices=devices)
    assert r.returncode == 0, r.stderr[-3000:]
    assert_same(ref, run)
    assert (run / R.ASIDE).exists() and any((run / R.ASIDE).iterdir())   # tails / uncommitted files were set aside
    log = (run / "train.log").read_text()
    assert "RESUME from the committed checkpoint" in log


def test_the_hooks_are_inert(tmp_path):
    a, b, c = tmp_path / "plain", tmp_path / "stubbed", tmp_path / "never"
    assert job(a).returncode == 0
    assert job(b, "--stub-hooks").returncode == 0
    r = job(c, kill="ckpt_committed:999")                 # set, but never fires: must not change any output
    assert r.returncode == 0, r.stderr[-2000:]
    assert_same(a, b)
    assert_same(a, c)
    for d in (a, b, c):
        for n in R.compared_files(d):
            assert KILL.encode() not in (d / n).read_bytes(), n


def _killed_after_two_commits(tmp_path):
    ref, base = tmp_path / "ref", tmp_path / "base"
    assert job(ref).returncode == 0
    r = job(base, kill="ckpt_committed:2")
    assert r.returncode == -9
    recs = [json.loads(x) for x in (base / "checkpoints.jsonl").read_text().splitlines()]
    assert [x["u"] for x in recs] == [2, 4]
    return ref, base


def test_corrupted_checkpoints_are_refused_and_fall_back(tmp_path):
    ref, base = _killed_after_two_commits(tmp_path)
    for kind in ("truncate", "flip", "torn"):
        d = tmp_path / kind
        shutil.copytree(base, d)
        st = d / "state_00004.msgpack"
        if kind == "truncate":
            st.write_bytes(st.read_bytes()[: len(st.read_bytes()) // 2])
        elif kind == "flip":
            b = bytearray(st.read_bytes())
            b[len(b) // 3] ^= 0x40
            st.write_bytes(bytes(b))
        else:
            cj = d / "checkpoints.jsonl"
            cj.write_bytes(cj.read_bytes()[:-7])                         # tear the last record
        r = job(d)
        assert r.returncode == 0, (kind, r.stderr[-2000:])
        log = (d / "train.log").read_text()
        if kind in ("truncate", "flip"):
            assert "REFUSED" in log and "state_00004.msgpack fails verification" in log, kind
        assert "RESUME from the committed checkpoint u=2" in log, kind
        assert_same(ref, d)


@pytest.mark.parametrize("args,extra_xla", [(["--seed", "1"], ""), (["--count-bonus"], ""),
                                            ([], "--xla_cpu_multi_thread_eigen=false"),
                                            (["--ckpt-every", "4"], "")])
def test_a_different_invocation_is_refused_before_any_write(tmp_path, args, extra_xla):
    base = tmp_path / "base"
    assert job(base, kill="ckpt_committed:1").returncode == -9
    before = tree(base)
    r = job(base, *args, extra_xla=extra_xla)
    assert r.returncode == 3 and "REFUSED: identity differs" in r.stderr, r.stderr[-2000:]
    assert tree(base) == before


def test_complete_run_reinvoked_writes_nothing_and_non_r2_dirs_are_refused(tmp_path):
    d = tmp_path / "done"
    assert job(d).returncode == 0
    before = tree(d)
    r = job(d)
    assert r.returncode == 0 and "already complete" in r.stdout
    assert tree(d) == before
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    (legacy / "meta.json").write_text("{}")
    r = job(legacy)
    assert r.returncode == 3 and "not an R2 run directory" in r.stderr


def test_legacy_resume_is_renamed_and_continue_finished_refuses_unfinished_runs(tmp_path):
    import m3_pilot as MP
    base = ["train", "--family", "F2_assay_novice", "--level", "L1i-r", "--arm", "nochannel", "--updates", "2",
            "--out", str(tmp_path / "out")]
    with pytest.raises(SystemExit, match="renamed --continue-finished"):
        MP.main(base + ["--resume", str(tmp_path)])
    unfinished = tmp_path / "unfinished"
    unfinished.mkdir()
    (unfinished / "identity.json").write_text("{}")
    (unfinished / "meta.json").write_text(json.dumps({"arm": "nochannel", "seed": 0, "planned_updates": 2}))
    with pytest.raises(SystemExit, match="not a finished run"):
        MP.main(base + ["--continue-finished", str(unfinished)])
    legacy_unfinished = tmp_path / "legacy_unfinished"
    legacy_unfinished.mkdir()
    (legacy_unfinished / "meta.json").write_text(json.dumps({"arm": "nochannel", "seed": 0, "planned_updates": 2}))
    (legacy_unfinished / "final.msgpack").write_bytes(b"x")
    with pytest.raises(SystemExit, match="not a finished run"):         # legacy: no updates_run -> unfinished
        MP.main(base + ["--continue-finished", str(legacy_unfinished)])


def test_chunk_must_divide_the_checkpoint_cadence(tmp_path):
    r = job(tmp_path / "x", "--chunk", "3", "--ckpt-every", "4")
    assert r.returncode != 0 and "must divide ckpt_every" in r.stderr
