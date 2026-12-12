"""Independent audit, round 2: structural map -- claims that HELD when attacked (these tests pass today).

The defects are in ``test_audit2_smap.py``.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

ENV = {"PYTHONPATH": str(SRC), "PATH": "/usr/bin:/bin"}
V2 = ROOT / "results" / "swm3" / "smap_v2"
EPS = {"R1": ROOT / "results" / "swm3" / "backfill_v2" / "system_R1" / "episodes",
       "round2A": ROOT / "results" / "swm3" / "backfill_v2" / "system" / "episodes"}


def test_ok_concurrent_merges_from_real_processes_lose_nothing(tmp_path):
    """8 OS processes x 12 episodes x 4 steps merged into one store at the same moment (``merge_episode``; fcntl
    lock + re-read): every episode is in the map exactly once, the clock and the observation log equal the number
    of steps, the version log has one line per save with no gap, no temp file is left."""
    workers, n = 8, 12
    d, start = tmp_path / "smap", tmp_path / "go"
    ps = [subprocess.Popen([sys.executable, str(HERE / "audit2_smap_worker.py"), str(d), str(w), str(n), str(start)],
                           env=ENV, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for w in range(workers)]
    start.write_text("go")
    errs = [p.communicate(timeout=300)[1] for p in ps]
    assert [p.returncode for p in ps] == [0] * workers, errs
    m = json.loads((d / "map.json").read_text())
    vs = [json.loads(x) for x in (d / "versions.jsonl").read_text().splitlines()]
    assert len(m["episodes"]) == len(set(m["episodes"])) == workers * n
    assert m["clock"] == workers * n * 4 == sum(x["n"] for x in m["obs"].values())
    assert [v["version"] for v in vs] == list(range(1, workers * n + 1)) and m["version"] == workers * n
    assert m["operations"]["post_depot/notes"]["ev"]["n_for"] == workers * n
    assert not [p.name for p in d.iterdir() if "tmp" in p.name]


@pytest.mark.parametrize("name", ["R1", "round2A"])
def test_ok_shipped_maps_pass_the_checker_against_their_episodes(tmp_path, name):
    if not (V2 / name).is_dir() or not EPS[name].is_dir():
        pytest.skip("results/swm3/smap_v2 or the episodes not present")
    d = tmp_path / name
    shutil.copytree(V2 / name, d)
    r = subprocess.run([sys.executable, "-m", "swm2.smap.check", str(d), "--episodes", str(EPS[name])],
                       capture_output=True, text=True, env=ENV)
    rep = json.loads(r.stdout)
    assert r.returncode == 0 and rep["evidence"]["steps_reparsed"] == rep["evidence"]["steps_reparsed_matching"] > 0
