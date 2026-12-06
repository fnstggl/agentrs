"""The Track A learner bundle and the in-process arm of the isolation equivalence demo (acceptance E11.C12).

`track_a_bundle()` builds the learner's own code directory: a package ``c6learner`` holding verbatim copies of the
Track A learner modules of crucible6.learn (`LEARN_FILES`; a test checks the bytes), the training driver
(`crucible6/iso/track_a_driver.py` as ``c6learner/drive.py``), and two stub modules standing in for the contract
modules crucible6.learn imports (``schema``, ``config``: the learners take their observation shapes and action count
from the client's `Spec`, so the stubs only need to exist; they hold no contract data). A jailed learner reads this
directory and the client package - no crucible6 module.

`in_process(...)` runs the same driver in ONE unjailed process against an in-process VecEnv (`LocalEnv`), with the
world seeds, reset key, wire casting (`host.wire_cast`), environment variables, CPU affinity and XLA flags of the
isolated arm; `isolated(...)` runs it through the four-role topology. `compare` checks bit equality.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

from . import fs

LEARN_FILES = ("learn/__init__.py", "learn/base.py", "learn/nets.py", "learn/ppo_rnn.py", "learn/random_policy.py")
_STUB_CONFIG = b'''"""Learner-bundle stub of crucible6.config: crucible6.learn.base imports WorldConfig only to recognise
it; a jailed learner gets its observation layout from crucible6_client.Spec, never a world configuration."""


class WorldConfig:
    pass
'''
_STUB_SCHEMA = b'''"""Learner-bundle stub of crucible6.schema (see config.py): never called for a Spec."""


def obs_shapes(cfg):
    raise RuntimeError("a jailed learner has no world schema: use crucible6_client.Spec")


def n_actions(cfg):
    raise RuntimeError("a jailed learner has no world schema: use crucible6_client.Spec")
'''


def bundle_files() -> dict:
    pkg = os.path.join(fs.src_root(), "crucible6")
    files = {"c6learner/__init__.py": b'"""Track A learner bundle (crucible6.iso.bundle)."""\n',
             "c6learner/config.py": _STUB_CONFIG, "c6learner/schema.py": _STUB_SCHEMA}
    for rel in LEARN_FILES:
        with open(os.path.join(pkg, rel), "rb") as fh:
            files["c6learner/" + rel] = fh.read()
    with open(os.path.join(pkg, "iso", "track_a_driver.py"), "rb") as fh:
        files["c6learner/drive.py"] = fh.read()
    return files


def track_a_bundle() -> str:
    return fs.code_tree("track-a", bundle_files())


class LocalEnv:
    """The RemoteVecEnv surface over an in-process VecEnv (the in-process arm of the demo)."""

    def __init__(self, vecenv, reset_key):
        from crucible6_client import Spec
        self.E, self.key = vecenv, reset_key
        self.spec = Spec(vecenv.obs_shapes, vecenv.n_actions, vecenv.n_worlds, vecenv.n_agents)
        self.n_worlds, self.n_agents = vecenv.n_worlds, vecenv.n_agents

    def reset(self, key=None):
        from .host import wire_cast
        return wire_cast(self.E.reset(self.key))

    def step(self, actions):
        from .host import wire_cast
        obs, r, done, info = self.E.step(actions)
        w = wire_cast(obs, r, done, info["valid"])
        return {"grid": w["grid"], "vec": w["vec"]}, w["reward"], w["done"], {"valid": w["valid"]}


_IN_PROCESS = r"""
import json, sys
spec = json.loads(sys.argv[1])
sys.path[:0] = spec["paths"]
import jax
from crucible6.config import WorldConfig
from crucible6.env.pool import WorldPool
from crucible6.env.vecenv import VecEnv
from crucible6.iso.bundle import LocalEnv
from c6learner import drive
cfg = WorldConfig.from_json(spec["cfg"])
pool = WorldPool.build(cfg, spec["seeds"], workers=1)
E = VecEnv(cfg, backend=spec["backend"], n_worlds=spec["n_worlds"], mode=spec["mode"], horizon=spec["horizon"],
           pool=pool, order=spec["order"])
key = jax.random.PRNGKey(spec["reset_seed"]) if spec["order"] == "shuffle" else None
out = drive.run(LocalEnv(E, key), seed=spec["seed"], n_updates=spec["n_updates"], hp=spec["hp"])
out["x64"] = bool(jax.config.jax_enable_x64)
print("C6RESULT " + json.dumps(out))
"""


def in_process(exp: dict, cores, timeout: float = 3600.0) -> dict:
    """The driver in one unjailed process with an in-process VecEnv (same env vars, affinity, XLA flags)."""
    from .launcher import address_space, role_env
    import tempfile
    work = tempfile.mkdtemp(prefix="inproc-", dir=fs.base())
    spec = dict(exp, paths=[track_a_bundle(), fs.src_root(), fs.site_packages()])
    cores = sorted(cores)

    def pre():
        import resource
        os.sched_setaffinity(0, cores)
        m = address_space(len(cores))
        resource.setrlimit(resource.RLIMIT_AS, (m, m))
    try:
        r = subprocess.run([sys.executable, "-I", "-S", "-B", "-c", _IN_PROCESS, json.dumps(spec)],
                           capture_output=True, text=True, timeout=timeout, env=role_env(work), cwd=work,
                           preexec_fn=pre)
    finally:
        import shutil
        shutil.rmtree(work, ignore_errors=True)
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith("C6RESULT ")]
    if r.returncode != 0 or not lines:
        raise RuntimeError(f"in-process run failed: {r.stderr[-3000:]}")
    return json.loads(lines[-1][len("C6RESULT "):])


def isolated(exp: dict, cores, timeout: float = 3600.0, jail: bool = True) -> dict:
    """The driver in a jailed learner process; the world in a jailed simulator process."""
    from .launcher import Cluster
    with Cluster(cores=cores, jail=jail) as c:
        sim, ends = c.start_simulator(n_channels=1, jail=jail)
        rep = sim.request({"op": "configure", "cfg": exp["cfg"], "backend": exp["backend"],
                           "n_worlds": exp["n_worlds"], "mode": exp["mode"], "horizon": exp["horizon"],
                           "order": exp["order"], "reset_seed": exp["reset_seed"],
                           "pool": {"kind": "training", "seeds": exp["seeds"]}}, timeout=timeout)
        if not rep.get("ok"):
            raise RuntimeError(f"simulator configure failed: {rep}")
        sim.request({"op": "serve"})
        ln = c.start_learner(code_dirs=[track_a_bundle()], channels=ends, jail=jail)
        out = ln.call("c6learner.drive:run", {"seed": exp["seed"], "n_updates": exp["n_updates"], "hp": exp["hp"]},
                      env_fd=ends[0].fileno(), timeout=timeout)
        out["learner_uid"], out["simulator_uid"] = ln.proc_uid, sim.proc_uid
        out["audit"] = sim.request({"op": "audit"})["audit"]
        return out


def compare(a: dict, b: dict) -> dict:
    first = next((i for i, (x, y) in enumerate(zip(a["step_digests"], b["step_digests"])) if x != y), None)
    return {"steps": len(a["step_digests"]), "first_divergent_step": first,
            "trace_equal": a["trace_sha256"] == b["trace_sha256"] and len(a["step_digests"]) == len(b["step_digests"]),
            "curve_equal": json.dumps(a["curve"], sort_keys=True) == json.dumps(b["curve"], sort_keys=True),
            "params_equal": a["params_sha256"] == b["params_sha256"], "opt_equal": a["opt_sha256"] == b["opt_sha256"]}
