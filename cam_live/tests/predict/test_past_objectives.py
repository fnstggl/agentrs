"""Opt-in ``past_objectives`` digest block: earlier objectives' own records, most recent kept first."""
from types import SimpleNamespace as NS

from cam_live.agent import CamLiveAgent


def _stub(budget):
    a = NS(settings=NS(proposer_past_objectives_chars=budget), digest_blocks={}, task=None, objective_ops=[],
           goal_level=None)
    a.set_digest_block = lambda name, block, max_chars=600: a.digest_blocks.__setitem__(name, (block, max_chars))
    a._past_objectives_text = lambda: CamLiveAgent._past_objectives_text(a)
    return a


def _finish(a, objective, ops):
    a.task = NS(objective=objective, objective_id="o")
    a.objective_ops = ops
    CamLiveAgent._remember_past_objective(a)


def test_records_kept_and_most_recent_first():
    a = _stub(400)
    _finish(a, "get login working", [{"operation": "sl.install", "args": '{"c": "auth"}', "status": "failed",
                                      "detail": "missing prerequisite tls"}, {"operation": "x", "args": ""}])
    _finish(a, "get search working", [{"operation": "sl.install", "args": '{"c": "tls"}', "status": "ok",
                                       "seen": "installed"}])
    txt = a.digest_blocks["past_objectives"][0]()
    assert "earlier objective 1: get login working" in txt and "missing prerequisite tls" in txt
    assert txt.index("objective 1") < txt.index("objective 2") and "installed" in txt
    assert "verified result: no verified outcome" in txt
    assert "  x " not in txt                                   # proposed but not executed: not a record
    a.settings.proposer_past_objectives_chars = 220            # tight budget: the most recent objective stays
    txt = a._past_objectives_text()
    assert "get search working" in txt and "get login working" not in txt


def test_off_by_default():
    a = _stub(0)
    _finish(a, "o", [{"operation": "y", "args": "", "status": "ok"}])
    assert "past_objectives" not in a.digest_blocks and not getattr(a, "past_objectives", None)
