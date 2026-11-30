"""Experience contract invariants and the verbatim-ness of the vendored OEL pieces."""
import hashlib
from pathlib import Path

import pytest
import torch

import cam_reuse
from cam_reuse.envs.servicelab import ServiceLabTask, text_inventory
from cam_reuse.experience import Behaviour, Candidate, ExperienceStore, Feedback, Step
from cam_reuse.path_a import oel


def _step(**kw):
    c = [Candidate(text="a", op="inspect"), Candidate(text="b", op="install")]
    d = dict(lifetime="L", episode="e", t=0, objective="o", env="x", obs="o0", candidates=c, action=1,
             behaviour=Behaviour(policy="p", probs=[0.5, 0.5]))
    d.update(kw)
    return Step(**d)


def test_store_roundtrip_and_feedback(tmp_path):
    s = ExperienceStore(tmp_path / "e.sqlite")
    sid = s.append(_step())
    s.add_feedback(sid, Feedback(kind="verified", value=1.0, verified=True))
    (st,) = list(s.steps())
    assert st.executed.text == "b" and st.behaviour.probs == [0.5, 0.5]
    assert s.feedback(sid)[0].verified


def test_imagined_steps_are_refused(tmp_path):
    s = ExperienceStore(tmp_path / "e.sqlite")
    with pytest.raises(ValueError):
        s.append(_step(source="imagined"))
    with pytest.raises(ValueError):
        _step(source="dreamed")
    with pytest.raises(ValueError):
        _step(action=5)


def test_vendored_sources_match_checksums():
    d = cam_reuse.THIRD_PARTY
    for sub in ("arrow", "oel", "dreamerv3_torch"):
        for ln in (d / sub / "SHA256SUMS").read_text().splitlines():
            h, name = ln.split()
            assert hashlib.sha256((d / sub / name).read_bytes()).hexdigest() == h, f"{sub}/{name} modified"


def test_oel_pieces_are_upstream():
    src = (cam_reuse.THIRD_PARTY / "oel" / "ray_trainer.py.orig").read_text()
    assert oel.EXPERIENCE_UPDATE_PROMPT in src
    lp = torch.log_softmax(torch.randn(2, 3, 7), -1)
    assert torch.allclose(oel.kl_penalty(lp, lp, "full"), torch.zeros(2, 3), atol=1e-6)
    t = torch.log_softmax(torch.randn(2, 3, 7), -1)
    ref = (lp.exp() * (lp - t)).sum(-1)
    assert torch.allclose(oel.kl_penalty(lp, t, "full"), ref)
    assert oel.parse_experience("x\n- EXPERIENCE ITEM: a - EXPERIENCE ITEM: b") == \
        "- EXPERIENCE ITEM: a\n- EXPERIENCE ITEM: b"


def test_servicelab_invalid_action_consumes_a_decision():
    t = ServiceLabTask(0, "user login", budget=2)
    r = t.step_invalid("unknown tool")
    assert r.status == "failed" and not t.done
    t.step_invalid("x")
    assert t.done
    assert t.match({"name": "install", "arguments": {"component": "database", "variant": "nope"}})[0] is None
    i, _ = t.match({"name": "inspect", "arguments": {"component": "database"}})
    assert t.candidates()[i].text == 'inspect(component="database")'


def test_inventory_covers_achievement_texts():
    inv = set(text_inventory())
    assert any(x.endswith("verified: feature check passed: user login") for x in inv)
