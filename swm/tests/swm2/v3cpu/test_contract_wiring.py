"""In a temporary clone with the real launcher and the real reader: changed contract, missing header, wrong role and a cut check each stop the claim"""
import json
import os
import shutil
import subprocess
import sys

import pytest

from swm2.v3cpu import pins

HERE = os.path.join(pins.ROOT, "swm")


def call(root, script, *a):
    env = dict(os.environ, PYTHONPATH=os.path.join(root, "swm", "src"), OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    env.pop("AGENTRS_V3_OUT", None)
    r = subprocess.run([sys.executable, "-W", "ignore", os.path.join(root, "swm", "experiments", "swm3", "v3cpu", script), *a], env=env, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


@pytest.fixture(scope="module")
def first(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("clone") / "c")
    subprocess.check_call([os.path.join(pins.ROOT, "swm", "experiments", "swm3", "v3cpu", "frozen.sh"), root])
    for d in pins.OWN:                                                                       # the programs as they are now, committed or not
        shutil.rmtree(os.path.join(root, d), ignore_errors=True)
        shutil.copytree(os.path.join(pins.ROOT, d), os.path.join(root, d), ignore=shutil.ignore_patterns("__pycache__"))
    return root


@pytest.fixture
def clone(first, tmp_path):
    shutil.copytree(first, str(tmp_path / "c"), symlinks=True)
    return str(tmp_path / "c")


def everything(root):
    out = [call(root, "launch.py", "plan", "wiring-1"), call(root, "launch.py", "run", "wiring-1"), call(root, "read.py", "wiring-1")]
    return [c for c, _ in out], " ".join(t for _, t in out), os.path.exists(os.path.join(root, "swm", "results", "swm3", "v3cpu", "RESULT_wiring-1.json"))


def test_the_sound_path_reports(clone):
    codes, text, there = everything(clone)
    assert codes == [0, 0, 0] and there, text
    o = json.load(open(os.path.join(clone, "swm", "results", "swm3", "v3cpu", "RESULT_wiring-1.json")))
    assert abs(o["result"]["made"]["variants"]["made"]["score.py"]["edge32"] - 0.05) < 1e-9


def edit(root, f, a, b):
    p = os.path.join(root, f)
    s = open(p).read()
    assert a in s
    open(p, "w").write(s.replace(a, b, 1))


@pytest.mark.parametrize("what", ["contract", "header", "role", "package"])
def test_a_broken_contract_stops_launcher_and_reader(clone, what):
    assert call(clone, "launch.py", "plan", "wiring-1")[0] == 0 and call(clone, "launch.py", "run", "wiring-1")[0] == 0
    if what == "contract":
        edit(clone, "v3/CONTRACT.md", "Report nulls and reversals.", "Report successes.")
    elif what == "header":
        s = open(os.path.join(clone, "CLAUDE.md")).read()
        open(os.path.join(clone, "CLAUDE.md"), "w").write(s.split("<!-- End AgentRS v3.1 owner priority -->\n\n")[1])
    elif what == "role":
        edit(clone, "swm/src/swm2/v3cpu/pins.py", 'ROLE = "cpu"', 'ROLE = "gpu"')
    else:
        open(os.path.join(clone, "v3", "json.py"), "w").write("")
    c, t = call(clone, "launch.py", "plan", "wiring-2")
    assert c != 0 and "contract check failed" in t
    c, t = call(clone, "launch.py", "run", "wiring-1")
    assert c != 0
    c, t = call(clone, "read.py", "wiring-1")
    assert c == 2 and "INVALID" in t and not os.path.exists(os.path.join(clone, "swm", "results", "swm3", "v3cpu", "RESULT_wiring-1.json"))


def test_a_cut_check_leaves_records_nobody_reads(clone):
    """The launcher runs without the check: it computes, and the reader refuses what it computed"""
    edit(clone, "swm/experiments/swm3/v3cpu/launch.py", "receipt = pins.preflight()", 'receipt = {"seal": "skipped"}')
    edit(clone, "swm/experiments/swm3/v3cpu/launch.py", 'contract=receipt["rev"], code=receipt["code"]', 'contract="", code=""')
    codes, text, there = everything(clone)
    assert codes == [0, 0, 2] and not there and "not started by a launcher that checked the contract" in text
