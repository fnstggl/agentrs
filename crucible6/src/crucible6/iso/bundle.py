"""The Track A learner bundle and the in-process arm of the isolation equivalence demo (acceptance E11.C12).

`track_a_bundle()` builds the learner's own code directory: a package ``c6learner`` holding verbatim copies of the
crucible6.learn modules in the transitive import closure of the learner entry point (`learner_closure`; a test checks
the closure and the bytes), the training driver (`crucible6/iso/track_a_driver.py` as ``c6learner/drive.py``), and
stub modules standing in for the two contract modules the learners import (`STUBS`: ``schema``, ``config``; the
learners take their observation shapes and action count from the client's `Spec`, so the stubs only need to exist and
hold no contract data). The closure is computed from the sources (every import statement, module-level or not,
relative imports resolved), so a learner module added to crucible6.learn is bundled automatically, and it fails loudly
(`BundleError`, with the import chain) when it reaches any other crucible6 module - simulator, evaluator, generator,
backends, kernel, artifacts, laws, evaluation, experience interface or isolation code - or a third-party package
outside the learners' site-packages allow-list. A jailed learner reads this directory and the client package - no
crucible6 module.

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

LEARNER_ENTRY = "crucible6.learn"
LEARNER_PACKAGE = "crucible6.learn"          # bundled verbatim (as c6learner.learn)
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
# contract modules the learners may import, replaced by stubs: module -> (stub source, names a `from` import may take)
STUBS = {"crucible6.config": (_STUB_CONFIG, {"WorldConfig"}), "crucible6.schema": (_STUB_SCHEMA, set())}


class BundleError(RuntimeError):
    pass


def _module_file(src: str, mod: str) -> str | None:
    base = os.path.join(src, *mod.split("."))
    if os.path.isfile(base + ".py"):
        return base + ".py"
    if os.path.isfile(os.path.join(base, "__init__.py")):
        return os.path.join(base, "__init__.py")
    return None


def _imports(src: str, mod: str, path: str) -> list:
    """(module, names taken by a `from` import or None, line) of every import statement in `path`."""
    import ast
    tree = ast.parse(open(path, encoding="utf-8").read(), path)
    pkg = mod if path.endswith("__init__.py") else mod.rpartition(".")[0]
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            out += [(a.name, None, n.lineno) for a in n.names]
        elif isinstance(n, ast.ImportFrom):
            if n.level:
                parts = pkg.split(".")
                if n.level - 1 > len(parts) - 1:
                    raise BundleError(f"{mod}:{n.lineno}: relative import beyond the top-level package")
                base = ".".join(parts[:len(parts) - (n.level - 1)])
                base = f"{base}.{n.module}" if n.module else base
            else:
                base = n.module or ""
            for a in n.names:
                sub = f"{base}.{a.name}"
                if a.name != "*" and _module_file(src, sub):
                    out.append((sub, None, n.lineno))          # `from pkg import module`
                else:
                    out.append((base, {a.name}, n.lineno))
    return out


def learner_closure(src: str | None = None, entry: str = LEARNER_ENTRY) -> dict:
    """The transitive import closure of `entry` inside crucible6: {"modules": the crucible6.learn modules (bundled
    verbatim), "stubs": the contract modules replaced by stubs, "third_party": top-level packages imported}. Raises
    BundleError when the closure reaches any other crucible6 module or a stub name the stub does not provide."""
    import sys
    src = src or fs.src_root()
    parent = {entry: None}
    todo, mods, stubs, third = [entry], set(), set(), set()

    def chain(m):
        out = []
        while m is not None:
            out.append(m)
            m = parent.get(m)
        return " <- ".join(out)
    while todo:
        m = todo.pop()
        path = _module_file(src, m)
        if path is None:
            raise BundleError(f"{m} is not a module of {src} ({chain(m)})")
        mods.add(m)
        for target, names, line in _imports(src, m, path):
            top = target.split(".")[0]
            if top != "crucible6":
                if top and top not in sys.stdlib_module_names:
                    third.add(top)
                continue
            if target == LEARNER_PACKAGE or target.startswith(LEARNER_PACKAGE + "."):
                if target not in parent:
                    parent[target] = m
                    todo.append(target)
                continue
            if target in STUBS:
                allowed = STUBS[target][1]
                if names is not None and not names <= allowed:
                    raise BundleError(f"{m}:{line} imports {sorted(names - allowed)} from {target}, which the "
                                      f"learner bundle's stub does not provide ({chain(m)})")
                stubs.add(target)
                continue
            raise BundleError(f"the learner code reaches {target} ({m}:{line}; {chain(m)}): a learner may import only "
                              f"{LEARNER_PACKAGE}, the stubbed contract modules {sorted(STUBS)} and its allowed "
                              f"site-packages")
    return {"modules": sorted(mods), "stubs": sorted(stubs), "third_party": sorted(third)}


def _site_names() -> set:
    names = set()
    for e in fs.site_closure(fs.LEARNER_MODULES):
        if e.endswith((".dist-info", ".libs")):
            continue
        names.add(e[:-3] if e.endswith(".py") else e)
    return names


def learn_files(src: str | None = None) -> list:
    """Paths (relative to crucible6/) of the crucible6.learn modules bundled verbatim."""
    src = src or fs.src_root()
    pkg = os.path.join(src, "crucible6")
    return [os.path.relpath(_module_file(src, m), pkg) for m in learner_closure(src)["modules"]]


def bundle_files() -> dict:
    import sys
    src = fs.src_root()
    cl = learner_closure(src)
    missing = [t for t in cl["third_party"] if t not in _site_names()]
    if missing:
        raise BundleError(f"the learner code imports {missing}, which is not in the learners' site-packages "
                          f"allow-list (crucible6.iso.fs.LEARNER_MODULES)")
    pkg = os.path.join(src, "crucible6")
    files = {"c6learner/__init__.py": b'"""Track A learner bundle (crucible6.iso.bundle)."""\n'}
    for m in cl["stubs"]:
        files["c6learner/" + m.split(".", 1)[1].replace(".", "/") + ".py"] = STUBS[m][0]
    for m in cl["modules"]:
        path = _module_file(src, m)
        with open(path, "rb") as fh:
            files["c6learner/" + os.path.relpath(path, pkg)] = fh.read()
    driver = os.path.join(pkg, "iso", "track_a_driver.py")
    for target, _, line in _imports(src, "c6learner.drive", driver):
        top = target.split(".")[0]
        if target != "c6learner.learn" and top not in sys.stdlib_module_names and top not in _site_names():
            raise BundleError(f"the driver imports {target} (line {line}): only c6learner.learn, the standard library "
                              f"and the learners' site-packages are available in the jail")
    with open(driver, "rb") as fh:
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
    from .launcher import Cluster, address_space, role_env
    import tempfile
    cores = Cluster._own_cores(cores)          # never pinned outside the caller's own CPUs (C6-ISO-6)
    work = tempfile.mkdtemp(prefix="inproc-", dir=fs.base())
    spec = dict(exp, paths=[track_a_bundle(), fs.src_root(), fs.site_packages()])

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
