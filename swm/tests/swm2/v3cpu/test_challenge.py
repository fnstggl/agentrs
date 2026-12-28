"""The blind challenge must pass a researcher that uses what it is told after row 8 and fail those that do not. Toy laws; those of the challenge are not here."""
import importlib.util
import os
import sys

import numpy as np
import pytest

from swm2.v3cpu import challenge as CH

_s = importlib.util.spec_from_file_location("challenge_command", os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "v3cpu", "challenge.py"))
CMD = importlib.util.module_from_spec(_s)
_s.loader.exec_module(CMD)
law, answers = CMD.law, CMD.answers


def test_twins_are_the_same_until_row_eight():
    pub, priv = CH.make(law, b"toy", pairs=24)
    assert (pub["y"][:, 0, :8] == pub["y"][:, 1, :8]).all() and pub["X"].shape == (24, 128, 8, 4)
    w = priv["kind"] == "reversed"
    assert (pub["y"][w, 0, 8:] != pub["y"][w, 1, 8:]).mean() > .3 and (pub["y"][priv["kind"] == "same", 0] != pub["y"][priv["kind"] == "same", 1]).mean() < .1      # one law, noise of their own
    assert "kind" not in pub and sorted(np.unique(priv["kind"])) == sorted(CH.KINDS) and CH.digest(CH.make(law, b"toy", pairs=24)[0]) == CH.digest(pub) != CH.digest(CH.make(law, b"other", pairs=24)[0])


def test_only_a_researcher_that_uses_late_messages_passes():
    pub, priv = CH.make(law, b"toy 2", pairs=48)
    good, bad = CH.judge(pub, priv, answers(pub)), CH.judge(pub, priv, answers(pub, uses=False))
    assert good["reversed"]["own over"]["late"][1] > 0 and good["reversed"]["own over"]["graph"][1] > 0 and good["reversed"]["twins deploy different graphs"] > .7
    assert bad["verdict"] == "UNSUPPORTED" and bad["reversed"]["twins deploy different graphs"] == 0 and bad["reversed"]["own over"]["late"] == [0, 0, 0]
    assert good["same"]["twins deploy different graphs"] == 0 and good["verdict"] in ("SUPPORTED", "INCONCLUSIVE")


@pytest.mark.parametrize("wrong", ["rows", "missing", "sum", "work"])
def test_wrong_answers_are_refused(wrong):
    pub, priv = CH.make(law, b"toy", pairs=24)
    a = answers(pub, uses=False)
    if wrong == "rows":
        a["digest"] = "0"
    elif wrong == "missing":
        a.pop("noprobe")
    elif wrong == "sum":
        a["own"]["logp"] = a["own"]["logp"] + .1
    else:
        a["own"]["work"] = a["own"]["work"] * 1.0
    with pytest.raises(CH.Refused):
        CH.judge(pub, priv, a)


def test_the_command_reproduces_the_verdict_from_files(tmp_path):
    a = CMD.dev(str(tmp_path))
    b = CMD.verdict(*(str(tmp_path / n) for n in ("public.npz", "private.npz", "answers.npz")))
    assert a == b and a["result"]["reversed"]["own over"]["late"][1] > 0
    z = CMD.read(str(tmp_path / "answers.npz"))
    z["own"]["logp"] = z["restart"]["logp"]
    CMD.store(str(tmp_path / "other.npz"), z)
    assert CMD.verdict(str(tmp_path / "public.npz"), str(tmp_path / "private.npz"), str(tmp_path / "other.npz"))["result"]["verdict"] == "UNSUPPORTED"
