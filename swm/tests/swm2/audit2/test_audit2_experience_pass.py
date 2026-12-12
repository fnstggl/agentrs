"""Independent audit, round 2: experience pipeline v2 -- claims that HELD when attacked (these tests pass today).

The defects are in ``test_audit2_experience.py``.
"""
import itertools
import json
import shutil
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
SWM = HERE.parents[2]
for _p in (str(SWM / "src"), str(HERE.parent / "experience")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from xp_helpers import Harness, ep_fix, ep_task  # noqa: E402

from swm2.experience import ExperiencePipeline, all_experiences  # noqa: E402
from swm2.experience.audit import audit  # noqa: E402
from swm2.experience.backfill import backfill  # noqa: E402
from swm2.experience.store import ExperienceFiles  # noqa: E402
from swm2.knowledge import Repository  # noqa: E402

V1 = SWM / "results" / "swm3" / "backfill"
V2 = SWM / "results" / "swm3" / "backfill_v2"
EPS = {"fix": lambda n: ep_fix(n, "b", 1.0), "plain": lambda n: ep_task(n, "a"), "neg": lambda n: ep_fix(n, "c", 0.5)}


@pytest.mark.parametrize("order", list(itertools.permutations(["fix", "plain", "neg"])))
def test_ok_contrast_field_cites_only_full_score_episodes_whose_own_trace_shows_the_error(tmp_path, order):
    """The real XP-D8 test (round 1's reproducer reads ``sources`` and now passes vacuously: contrast moved to the
    ``contrast`` field). In every arrival order the negative experience is released from hold, cites exactly the
    full-score episode that itself shows error -> fix, never the full-score episode without the error, and keeps
    no contrast entry in ``sources``."""
    h = Harness(tmp_path)
    kind_of = {}
    for n, k in enumerate(order, 1):
        r = EPS[k](n)
        kind_of[r["episode_id"]] = (k, r)
        h.run(r)
    (neg,) = h.exps("negative")
    assert not h.xp.files.held()
    contrast = neg.payload.get("contrast") or []
    assert contrast, "the negative experience cites no contrast episode"
    assert [kind_of[s["episode"]][0] for s in contrast] == ["fix"]
    for s in contrast:
        assert any(not t["ok"] for t in kind_of[s["episode"]][1]["transitions"])
    assert not [s for s in neg.payload["sources"] if s.get("role") == "contrast"]
    assert audit(tmp_path, h.repo)["ok"]


def _snap(root):
    repo = Repository.open(root / "knowledge")
    return {e.id: json.dumps(e.payload, sort_keys=True) for e in all_experiences(repo, None) if e.status != "retired"}, repo


def test_ok_v1_store_upgrade_accounts_for_every_full_score_episode_and_is_idempotent(tmp_path):
    """Round-1 (extraction version 1) store -> ``backfill`` (which re-extracts): no job file of the old store is
    quarantined, every full-score episode is accounted for, the result equals the shipped v2 store payload for
    payload, and a second backfill changes nothing."""
    if not (V1 / "system").is_dir() or not (V2 / "system").is_dir():
        pytest.skip("results/swm3/backfill{,_v2}/system not present")
    root = tmp_path / "system"
    shutil.copytree(V1 / "system", root, symlinks=True)
    assert not ExperienceFiles(root).scan_jobs()[1]
    rep = backfill(root)
    a = rep["audit"]
    assert a["ok"] and sum(a["accounted"].values()) == a["full_score_episodes"] == 11
    assert not ExperienceFiles(root).quarantined()
    s1, repo = _snap(root)
    head = repo.head
    rep2 = backfill(root)
    s2, repo2 = _snap(root)
    assert rep2["jobs_done_this_run"] == 0 and repo2.head == head and s1 == s2
    ref = tmp_path / "ref"
    shutil.copytree(V2 / "system", ref, symlinks=True)
    assert s1 == _snap(ref)[0]


@pytest.mark.parametrize("name", ["system", "system_R1"])
def test_ok_forced_reextraction_of_the_real_stores_is_deterministic(tmp_path, name):
    """``reextract(force=True)`` + drain, twice, on a copy of each shipped v2 store: the same served ids and
    byte-identical payloads each time; the audit stays ok; no entry is lost."""
    if not (V2 / name).is_dir():
        pytest.skip("results/swm3/backfill_v2 not present")
    root = tmp_path / name
    shutil.copytree(V2 / name, root, symlinks=True)
    s0, repo = _snap(root)
    xp = ExperiencePipeline(root, repo, known=lambda ev: True)
    for _ in range(2):
        xp.reextract(force=True)
        xp.drain(("extract",))
        assert {e.id: json.dumps(e.payload, sort_keys=True) for e in all_experiences(repo, None)
                if e.status != "retired"} == s0
        assert audit(root, repo)["ok"]
