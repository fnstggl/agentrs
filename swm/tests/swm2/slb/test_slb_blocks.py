"""L0 of the SLB block adapter: visible projection, ids, prequential replay into the world model (pure; no LLM)."""
from __future__ import annotations

import re

import pytest
from slbfix import MARK, Result

from swm2.slb.blocks import (VISIBLE_FIELDS, VisibleEpisode, episode_entry_id, episode_key, project, replay_block,
                             slug, summarize_slots)
from swm2.slb.fmeasure import evidence_t
from swm2.wm import WorldModel
from swm2.wm.extract_slb import load_parse_record

PARSE = load_parse_record()[0]


class Spy:
    """Records which attributes are read."""

    def __init__(self, d: dict) -> None:
        object.__setattr__(self, "_d", dict(d, task_id=MARK, family=MARK, slice=MARK, category=MARK))
        object.__setattr__(self, "read", set())

    def __getattr__(self, k: str):
        self.read.add(k)
        return self._d[k]


def test_project_reads_only_visible_fields(blocks):
    spies = [Spy(d) for d in blocks[0]]
    eps = project(reversed(spies))
    assert set().union(*(s.read for s in spies)) == set(VISIBLE_FIELDS)
    assert [e.timestamp for e in eps] == sorted(d["timestamp"] for d in blocks[0])
    assert not hasattr(eps[0], "task_id")
    assert MARK not in repr(eps)


def test_project_never_touches_task_id(blocks):
    eps = project(Result(d) for d in blocks[0])  # Result.task_id raises
    assert len(eps) == 12 and isinstance(eps[0], VisibleEpisode)


def test_ids():
    assert slug("Banking L1!") == "banking-l1"
    assert episode_key("banking", 37) == "banking:t37"
    assert episode_entry_id("banking", 37) == "e-banking-t37"
    assert evidence_t("e-banking-t37") == 37
    assert evidence_t("banking:t37:s2") == 37
    assert evidence_t("r-something") is None


def _replay(eps, wm=None):
    wm = wm or WorldModel()
    return wm, replay_block(wm, eps, "banking", PARSE)


def test_replay_block_slots_and_transitions(blocks):
    eps = project(Result(d) for d in blocks[0])
    wm, l0 = _replay(eps)
    assert sorted(l0["transitions"]) == [e.timestamp for e in eps]
    for t, tids in l0["transitions"].items():
        assert tids and all(re.fullmatch(rf"banking:t{t}:s\d+", x) for x in tids)
        assert all(x in wm.store.by_id for x in tids)
    rew = [s for s in l0["slots"] if s["target"] == "reward"]
    assert len(rew) == len(l0["decisions"]) and 0 < len(rew) <= len(eps)
    assert {s["observed"] for s in rew} <= {0.0, 1.0} | {e.reward for e in eps}
    assert all(s["bits"] >= 0 and 0 <= s["p_obs"] <= 1 for s in l0["slots"])
    s = l0["summary"]
    for tg in ("status", "shape", "reward"):
        assert abs(s[tg]["accuracy"] + s[tg]["surprise_rate"] - 1) < 1e-9
    assert sum(s["events"].values()) == len(l0["events"])


def test_replay_is_prequential(blocks):
    """The score of an episode is predicted before it is revealed: flipping the last episode's reward changes what
    is observed, never what was predicted for it."""
    eps = project(Result(d) for d in blocks[0])
    last = eps[-1]
    flipped = eps[:-1] + [VisibleEpisode(last.instruction, last.timestamp, 1.0 - last.reward, last.record)]
    _, a = _replay(eps)
    _, b = _replay(flipped)
    pa = [(s["tid"], s["target"], s["predicted"], s["has"]) for s in a["slots"]]
    pb = [(s["tid"], s["target"], s["predicted"], s["has"]) for s in b["slots"]]
    assert pa == pb
    ra = [s for s in a["slots"] if s["target"] == "reward" and s["t"] == last.timestamp]
    rb = [s for s in b["slots"] if s["target"] == "reward" and s["t"] == last.timestamp]
    if ra:
        assert ra[0]["observed"] != rb[0]["observed"]


def test_replay_learns_across_blocks(blocks):
    """Same world model across blocks: the second block is predicted from what the first taught it."""
    wm, a = _replay(project(Result(d) for d in blocks[0]))
    n0 = len(wm.store)
    _, b = _replay(project(Result(d) for d in blocks[1]), wm)
    assert len(wm.store) > n0
    assert b["summary"]["status"]["accuracy"] >= 0.5


def test_summarize_slots_math():
    slots = [{"target": "reward", "hit": True, "bits": 0.5}, {"target": "reward", "hit": False, "bits": 3.0},
             {"target": "status", "hit": True, "bits": 0.1}]
    ev = [{"kind": "drift_suspected", "transition_id": "banking:t3:s1", "target": "reward", "hypothesis_ids": ["h"]},
          {"kind": "violated", "transition_id": "banking:t3:s1", "target": "reward"}]
    s = summarize_slots(slots, ev)
    assert s["reward"] == {"n": 2, "accuracy": 0.5, "surprise_rate": 0.5, "mean_bits": 1.75}
    assert s["status"]["accuracy"] == 1.0 and "shape" not in s
    assert s["events"] == {"drift_suspected": 1, "violated": 1}
    assert s["drift_suspected"][0]["transition"] == "banking:t3:s1"


@pytest.mark.parametrize("bad", ["", "no record"])
def test_replay_tolerates_empty_records(bad, blocks):
    d = dict(blocks[0][0], record=bad)
    _, l0 = _replay(project([Result(d)]))
    assert l0["transitions"][d["timestamp"]] is not None
