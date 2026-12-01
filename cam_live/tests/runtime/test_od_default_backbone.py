"""OD (directive 2026-11-29d, operator instruction "Continue using Ornith as CAM Live's primary backbone. This should be
made the New default moving forward."): Ornith-1.5-9B is the default configuration, the Qwen3-4B default before it is
kept as configs/qwen3_4b.yaml, and the records of live attempts 5 and 6 resolve exactly as before. The launcher, the
doctor and the preflight agree on the interpreter the configured backbone needs (runtime/defaults.py). CPU, no GPU."""
import hashlib
import json
import os
import subprocess
import sys

import pytest

from cam_live.config import PROJECT_ROOT, CamLiveConfig, load_config_dict
from cam_live.runtime import defaults, doctor, preflight

CONFIGS = os.path.join(PROJECT_ROOT, "configs")
LAB = os.path.join(PROJECT_ROOT, "tasks", "lab_staging.yaml")

#: sha256 of the resolved mapping (``load_config_dict``, canonical JSON) of each record: configs/qwen3_4b.yaml is the
#: configs/cam_live.yaml of c78b1b26 (the Qwen3-4B default), configs/ornith_live.yaml (attempt 5) and
#: configs/ornith_live6.yaml (attempt 6) resolve as they did at c78b1b26, before the default changed
RECORDS = {"qwen3_4b.yaml": "f0dfa3be45e0e076e941a8be06b3e2a555ad9d20d13374043325f4ebccf60e69",
           "ornith_live.yaml": "97eba966476d28222a01db0f3601f629030b652e5f8460bfef2cc4cd71d73a39",
           "ornith_live6.yaml": "e63c33054d982dd10aa512d812b060fa1d8b5c292c99fb356a64db66a99fe237"}


def _sha(name):
    return hashlib.sha256(json.dumps(load_config_dict(os.path.join(CONFIGS, name)), sort_keys=True).encode()).hexdigest()


def test_the_records_resolve_exactly_as_before():
    for name, sha in RECORDS.items():
        assert _sha(name) == sha, f"configs/{name} is a record: it must resolve as it did at c78b1b26"
    q = CamLiveConfig.load(os.path.join(CONFIGS, "qwen3_4b.yaml"))
    assert (q.backbone.name, q.backbone.revision, q.backbone.loader) == (
        "Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c", "causal_lm")
    assert q.section("nn")["max_prompt_tokens"] == 8192 and q.section("agent")["selection_rule"] == "backbone_prior"
    assert "consequence" not in q.sections and "la" not in q.sections


def test_the_default_is_ornith_with_attempt_6s_model():
    """The default builds attempt 6's model (backbone, core and the sections that define heads and prompts), so
    attempt 6's checkpoints warm-start it without an architecture-signature mismatch."""
    d = CamLiveConfig.load()
    a6 = CamLiveConfig.load(os.path.join(CONFIGS, "ornith_live6.yaml"))
    assert d.backbone.name == "ornith-ai/Ornith-1.5-9B" and d.backbone.loader == "qwen3_5"
    assert d.backbone.revision == "489cb97981b8654bcfcf30ce1f94ed1b62e07b53"
    assert d.backbone == a6.backbone and d.core == a6.core
    # nn.gen_batch (how many samples are generated at once) is computation only, not architecture (2026-11-30: 1
    # in the default, for the live prompt's memory); nn.max_prompt_tokens is the generation window (2026-12-01:
    # 32768 in the default - the native prompt's tool definitions alone are ~14 k tokens)
    strip = lambda sec, x: {k: v for k, v in x.items()                                                # noqa: E731
                            if not (sec == "nn" and k in ("gen_batch", "max_prompt_tokens"))}
    assert d.section("nn")["max_prompt_tokens"] == 32768
    for sec in ("nn", "predict", "consequence"):
        assert strip(sec, d.section(sec)) == strip(sec, a6.section(sec)), sec
    assert d.section("agent")["proposer_format"] == "native"
    # written out in full: tools/planning_rehearsal.py reads the default file directly, without ``extends``
    import yaml
    with open(os.path.join(CONFIGS, "cam_live.yaml")) as f:
        assert "extends" not in (yaml.safe_load(f) or {})


def test_the_interpreter_follows_the_configured_backbone(capsys):
    root = os.path.dirname(PROJECT_ROOT)
    assert defaults.python_for(CamLiveConfig.load()) == os.path.join(root, ".venv_ornith", "bin", "python")
    assert defaults.python_for(defaults.default_config()) == os.path.join(root, ".venv_ornith", "bin", "python")
    qwen = os.path.join(CONFIGS, "qwen3_4b.yaml")
    assert defaults.python_for(CamLiveConfig.load(qwen)) == os.path.join(root, ".venv", "bin", "python")
    assert defaults.python_for(CamLiveConfig.debug()) == os.path.join(root, ".venv", "bin", "python")
    assert defaults.main(["--config", qwen]) == 0
    assert capsys.readouterr().out.strip() == os.path.join(root, ".venv", "bin", "python")
    assert defaults.main([]) == 0
    assert capsys.readouterr().out.strip() == os.path.join(root, ".venv_ornith", "bin", "python")


def test_doctor_and_preflight_refuse_ornith_in_an_interpreter_without_its_kernels(monkeypatch):
    for name in ("hardware_checks", "dependency_checks", "sandbox_checks", "service_user_checks"):
        monkeypatch.setattr(doctor, name, lambda *a, **k: [])           # no CUDA context, nothing slow
    monkeypatch.setattr(defaults, "have_module", lambda m: m != "fla")
    rep = doctor.run_doctor()                                           # no configuration given: the default
    by = {c["name"]: c for s in rep["sections"].values() for c in s}
    k = by["backbone_kernels"]
    assert k["ok"] is False and k["needed_for"] == "staging"
    assert "Ornith-1.5-9B" in k["detail"] and os.path.join(".venv_ornith", "bin", "python") in k["detail"]
    assert "backbone_kernels" in rep["summary"]["blocking_staging"]
    assert "backbone_kernels" in rep["summary"]["blocking_live"]
    pf = preflight.preflight(LAB)                                       # the same default, the same finding
    assert "backbone_kernels" in [m["item"] for m in pf["staging"]["missing"]]
    monkeypatch.setattr(defaults, "have_module", lambda m: True)
    rep = doctor.run_doctor()
    by = {c["name"]: c for s in rep["sections"].values() for c in s}
    assert by["backbone_kernels"]["ok"] is True and "backbone_kernels" not in rep["summary"]["blocking_staging"]
    # the Qwen3-4B record needs no extra kernels; the tiny test model gets no kernel check at all
    monkeypatch.setattr(defaults, "have_module", lambda m: False)
    q = {c["name"]: c for c in doctor.model_checks(CamLiveConfig.load(os.path.join(CONFIGS, "qwen3_4b.yaml")))}
    assert q["backbone_kernels"]["ok"] is True
    assert "backbone_kernels" not in {c["name"] for c in doctor.model_checks(CamLiveConfig.debug())}


def _fake_repo(tmp_path):
    """tools/launch_live.sh finds the repository from its own path: a copy of it with this source tree and two
    stand-in interpreters (shell wrappers around this one)."""
    repo = tmp_path / "repo"
    (repo / "cam_live" / "tools").mkdir(parents=True)
    src = os.path.join(PROJECT_ROOT, "tools", "launch_live.sh")
    (repo / "cam_live" / "tools" / "launch_live.sh").write_text(open(src).read())
    for d in ("src", "configs", "tasks"):
        os.symlink(os.path.join(PROJECT_ROOT, d), repo / "cam_live" / d)
    for venv in (".venv", ".venv_ornith"):
        (repo / venv / "bin").mkdir(parents=True)
        py = repo / venv / "bin" / "python"
        py.write_text(f"#!/bin/sh\nexec {sys.executable} \"$@\"\n")
        py.chmod(0o755)
    return repo


def test_the_launcher_defaults_to_the_interpreter_the_configuration_needs(tmp_path):
    repo = _fake_repo(tmp_path)
    sh = str(repo / "cam_live" / "tools" / "launch_live.sh")
    env = {k: v for k, v in os.environ.items() if k != "CAM_LIVE_PYTHON"}

    def run(*args, **extra):
        # no task file: the launcher picks its interpreter, prints its usage and exits 2 (nothing signed or started)
        p = subprocess.run(["bash", sh, *args], capture_output=True, text=True, env={**env, **extra}, timeout=60)
        assert p.returncode == 2, p.stderr
        return [ln for ln in p.stderr.splitlines() if ln.startswith("interpreter: ")]

    assert run() == [f"interpreter: {repo}/.venv_ornith/bin/python"]
    assert run("--config", os.path.join(CONFIGS, "ornith_live6.yaml")) == [f"interpreter: {repo}/.venv_ornith/bin/python"]
    assert run("--config", os.path.join(CONFIGS, "qwen3_4b.yaml")) == [f"interpreter: {repo}/.venv/bin/python"]
    assert run(CAM_LIVE_PYTHON=sys.executable) == [f"interpreter: {sys.executable}"]
    p = subprocess.run(["bash", sh], capture_output=True, text=True, timeout=60,
                       env={**env, "CAM_LIVE_PYTHON": str(tmp_path / "missing" / "python")})
    assert p.returncode == 4 and "not found" in p.stderr
