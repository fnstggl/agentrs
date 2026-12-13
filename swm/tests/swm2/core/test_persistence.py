"""Criterion I mechanics: kill the process mid-stream, restart from disk, compare digests, continue the stream."""
import json
import signal
import subprocess
import sys
from pathlib import Path

import pytest

WORKER = Path(__file__).resolve().parents[3] / "experiments" / "p2" / "toy_stream_worker.py"
KEYS = ("briefing", "predictions", "wm_hypotheses", "repo_content", "repo_tree", "skills", "n_episodes",
        "n_transitions")


def run(root, digests, *extra):
    return subprocess.run([sys.executable, str(WORKER), str(root), "--n", "10", "--digests", str(digests), *extra],
                          capture_output=True, text=True, timeout=300)


def lines(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines()]


@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    d = tmp_path_factory.mktemp("ref")
    r = run(d / "root", d / "dig.jsonl")
    assert r.returncode == 0, r.stderr[-2000:]
    return {x["pos"]: x["digests"] for x in lines(d / "dig.jsonl") if x["event"] == "saved"}


@pytest.mark.parametrize("point", ["mid_l2", "after_save"])
def test_kill_restart_continue(tmp_path, reference, point):
    root, dig = tmp_path / "root", tmp_path / "dig.jsonl"
    r = run(root, dig, "--kill-episode", "6", "--kill-point", point)
    assert r.returncode == -signal.SIGKILL
    saved = [x for x in lines(dig) if x["event"] == "saved"]
    last = saved[-1]
    assert last["pos"] == (5 if point == "mid_l2" else 6)
    # restart: what the restarted process serves equals what the killed one had at its last checkpoint
    r2 = run(root, dig)
    assert r2.returncode == 0, r2.stderr[-2000:]
    after = lines(dig)
    start = next(x for x in after if x["event"] == "start" and x["resumed"])
    assert start["pos"] == last["pos"]
    for k in KEYS:
        assert start["digests"][k] == last["digests"][k], k
    # the head is the checkpoint's own commit in both cases: commits of a killed task are undone with
    # restore(mode="reset"), which moves the branch back and keeps the abandoned head under refs/swm2/discarded/
    assert start["digests"]["repo_head"] == last["digests"]["repo_head"]
    if point == "mid_l2":
        journal = [json.loads(x) for x in (root / "journal.jsonl").read_text().splitlines()]
        res = [j for j in journal if j["kind"] == "resume" and j.get("repo_restored")]
        assert res and res[-1]["repo_restored"]["mode"] == "reset" and res[-1]["repo_restored"]["discarded_ref"]
        assert not res[-1]["repo_restored"]["new_commit"]
    # the stream continues to the end, and the checkpoints match the uninterrupted reference run
    final = [x for x in lines(dig) if x["event"] == "saved"][-1]
    assert final["pos"] == 10
    assert final["digests"]["n_episodes"] == reference[10]["n_episodes"]
    # (repo_tree is not compared across runs: the knowledge journal inside the tree records parent commit ids,
    # which carry wall-clock commit times; repo_content is Repository.content_digest(), which excludes it)
    for k in ("briefing", "predictions", "wm_hypotheses", "repo_content"):
        assert final["digests"][k] == reference[10][k], k
