"""Readings (swm2.gml.readings): detectors run in the sandbox, ranking prefers readings whose detector fires, each slot
of a wave gets a DIFFERENT reading, and with no readings the learner is request-for-request the baseline."""
from __future__ import annotations

import json
import sys
from types import SimpleNamespace as NS

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="needs the namespace sandbox")

SAME = "def detect(pairs):\n    return all(len(x) == len(y) and len(x[0]) == len(y[0]) for x, y in pairs)"
SMALLER = "def detect(pairs):\n    return all(len(y) * len(y[0]) < len(x) * len(x[0]) for x, y in pairs)"
BROKEN = "def detect(pairs):\n    raise ValueError('no')"
RS = {"readings": [{"name": "shrink", "look_for": "a part of the input", "detect": SMALLER, "prior": 5.0},
                   {"name": "same size", "look_for": "cell-wise change", "detect": SAME, "prior": 1.0},
                   {"name": "broken", "look_for": "x", "detect": BROKEN, "prior": 9.0}]}
PAIRS = [[[[1, 2], [3, 4]], [[2, 1], [4, 3]]], [[[5, 6], [7, 8]], [[6, 5], [8, 7]]]]


class Recorder:
    provider, model, effort = "fake", "fake", None

    def __init__(self):
        self.requests = []

    def chat(self, messages, **kw):
        self.requests.append(messages)
        return NS(text="RULE: x\n```python\ndef transform(grid):\n    return grid\n```",
                  raw={"choices": [{"finish_reason": "stop"}]},
                  usage=NS(prompt_tokens=1, completion_tokens=1, reasoning_tokens=0, cost_usd=0.0))


def test_detectors():
    from swm2.gml.readings import detect_many
    assert detect_many(RS["readings"], PAIRS) == [False, True, None]


def test_each_slot_gets_a_different_reading_ranked_by_detector_then_prior():
    from swm2.gml.readings import ReadingCarcLearner
    rec = Recorder()
    L = ReadingCarcLearner(rec, reading_state=RS, parallel=1, learn=False, learn_knowledge=False)
    w = L._open(NS(step=0, task_id="t", input=[[1, 2]], demo_requests_used=0, demo_cap=8))
    w.pos = [list(p) for p in PAIRS]
    L._wave(w, 5)
    firsts = [m[1]["content"] for m in rec.requests]
    heads = [f.split(" -- ")[0] for f in firsts if f.startswith("READING")]
    assert len(heads) == 3 and "same size" in heads[0] and "broken" in heads[1] and "shrink" in heads[2]
    assert sum(1 for f in firsts if not f.startswith("READING")) == 2      # slots 4-5: readings exhausted


def test_no_readings_is_the_baseline():
    from swm2.carc.ensemble import EnsembleCarcLearner
    from swm2.gml.readings import ReadingCarcLearner
    a, b = Recorder(), Recorder()
    for L in (EnsembleCarcLearner(a, parallel=1, learn=False, learn_knowledge=False),
              ReadingCarcLearner(b, reading_state=None, parallel=1, learn=False, learn_knowledge=False)):
        w = L._open(NS(step=0, task_id="t", input=[[1, 2]], demo_requests_used=0, demo_cap=8))
        w.pos = [list(p) for p in PAIRS]
        L._wave(w, 5)
    assert json.dumps(a.requests) == json.dumps(b.requests)
