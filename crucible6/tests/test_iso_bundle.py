"""The Track A learner bundle is the import closure of crucible6.learn (crucible6.iso.bundle.learner_closure): exactly
those modules, verbatim, plus the contract stubs and the driver; the bundler fails loudly when the closure reaches
simulator, evaluator, generator, backend, kernel, artifact, law, evaluation, environment or isolation code, a stub
name it does not provide, or a third-party package outside the learners' allow-list."""
import json
import os
import subprocess
import sys

import pytest

from crucible6.iso import bundle, fs

SRC = fs.src_root()


def test_the_bundle_is_exactly_the_closure_of_the_learner_entry_point():
    cl = bundle.learner_closure()
    assert "crucible6.learn" in cl["modules"] and "crucible6.learn.ppo_rnn" in cl["modules"]
    assert all(m == "crucible6.learn" or m.startswith("crucible6.learn.") for m in cl["modules"])
    assert set(cl["stubs"]) <= set(bundle.STUBS)
    files = bundle.bundle_files()
    want = {"c6learner/" + os.path.relpath(bundle._module_file(SRC, m), os.path.join(SRC, "crucible6"))
            for m in cl["modules"]}
    want |= {"c6learner/" + m.split(".", 1)[1] + ".py" for m in cl["stubs"]}
    want |= {"c6learner/__init__.py", "c6learner/drive.py"}
    assert set(files) == want, sorted(set(files) ^ want)
    for m in cl["modules"]:
        p = bundle._module_file(SRC, m)
        assert files["c6learner/" + os.path.relpath(p, os.path.join(SRC, "crucible6"))] == open(p, "rb").read(), m
    # learn/train.py and learn/toy.py import the experience interface: they are not learner code and stay out
    assert "c6learner/learn/train.py" not in files and "c6learner/learn/toy.py" not in files


def test_the_closure_covers_what_importing_the_learners_loads():
    code = ("import json, sys\nsys.path.insert(0, sys.argv[1])\nimport crucible6.learn\n"
            "print(json.dumps(sorted(m for m in sys.modules if m.startswith('crucible6.'))))")
    r = subprocess.run([sys.executable, "-I", "-c", code, SRC], capture_output=True, text=True, timeout=300,
                       env={"PATH": "/usr/bin:/bin", "JAX_PLATFORMS": "cpu"})
    assert r.returncode == 0, r.stderr[-2000:]
    loaded = set(json.loads(r.stdout.strip().splitlines()[-1]))
    learn = {m for m in loaded if m == "crucible6.learn" or m.startswith("crucible6.learn.")}
    assert learn == set(bundle.learner_closure()["modules"]), sorted(learn ^ set(bundle.learner_closure()["modules"]))


def _fake(tmp_path, init: str, extra: dict | None = None) -> str:
    src = tmp_path / "src"
    for rel, text in {"crucible6/__init__.py": "", "crucible6/config.py": "class WorldConfig: pass\n",
                      "crucible6/schema.py": "", "crucible6/gen/__init__.py": "", "crucible6/gen/world.py": "X = 1\n",
                      "crucible6/env/__init__.py": "", "crucible6/env/vecenv.py": "", "crucible6/learn/base.py":
                      "from .. import schema\nfrom ..config import WorldConfig\n",
                      "crucible6/learn/__init__.py": init, **(extra or {})}.items():
        p = src / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    return str(src)


@pytest.mark.parametrize("init,match", [
    ("from .base import WorldConfig\nfrom ..gen import world\n", "reaches crucible6.gen.world"),
    ("from .base import *\ndef f():\n    from ..env.vecenv import VecEnv\n", "reaches crucible6.env.vecenv"),
    ("import crucible6.gen.world\n", "reaches crucible6.gen.world"),
    ("from ..config import ChemistryBudget\n", "does not provide"),
    ("from .helper import x\n", "crucible6.learn.helper is not a module"),
])
def test_the_bundler_fails_loudly_outside_the_learner_package(tmp_path, init, match):
    src = _fake(tmp_path, init)
    with pytest.raises(bundle.BundleError, match=match):
        bundle.learner_closure(src)


def test_a_clean_fake_learner_package_is_accepted(tmp_path):
    src = _fake(tmp_path, "from .base import WorldConfig\nfrom . import algo\n",
                {"crucible6/learn/algo.py": "import numpy as np\nfrom .base import schema\n"})
    cl = bundle.learner_closure(src)
    assert cl["modules"] == ["crucible6.learn", "crucible6.learn.algo", "crucible6.learn.base"]
    assert cl["stubs"] == ["crucible6.config", "crucible6.schema"] and cl["third_party"] == ["numpy"]


def test_a_third_party_import_outside_the_allow_list_is_refused(monkeypatch):
    real = bundle.learner_closure
    monkeypatch.setattr(bundle, "learner_closure", lambda src=None: dict(real(src), third_party=["torch"]))
    with pytest.raises(bundle.BundleError, match="torch"):
        bundle.bundle_files()
