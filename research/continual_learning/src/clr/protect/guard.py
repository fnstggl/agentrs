"""Fail-closed protected computations with checksummed closure manifests and fresh-process persistence (RES-F, §17).

`ProtectedComputation` is a generic wrapper around a PURE read function `kernel(values, config, x) -> y` whose entire
dependency closure is declared up front:

  values    dict of arrays the kernel reads (everything: sealed banks in full, encoders, statistics, tables, keys,
            signature constants ...); held as read-only copies;
  config    JSON-able dict (gate rule, thresholds, temperatures, planner configuration, projection mode ...);
  protocol  {"dtype", "chunk"}: the kernel is ALWAYS evaluated on fixed-shape chunks of `chunk` rows (the last chunk
            zero-padded), so the bits of a row do not depend on the caller's batch size or batch-mates (BLAS blocking
            is a function of the shape only);
  code      the source files of the kernel (hashed);
  env       the numerical environment (clr.verify.numerical_env), minus keys explicitly declared irrelevant with a
            written justification (`env_exclude`).

Serving (`serve`) re-verifies the closure whenever anything may have changed (always, by default) and returns
(y, level): "bitwise" when every closure item is unchanged; "tolerance" when only the environment changed and the
registered probes still match their stored references within the declared tolerance (explicit downgrade); otherwise
it raises ClosureError (fail closed). It never serves silently with a changed closure.

Persistence: `save(path)` writes values, config, protocol, probes, reference outputs and the manifest through
clr.verify.save_state (per-array sha256 + zip CRC + whole-file sidecar) and appends the manifest digest to an
out-of-band lineage ledger (a forger who recomputes every in-file checksum still has to forge the ledger);
`load(path, kernel, ledger=...)` re-derives the manifest from the loaded state + current code + current environment
and verifies it against the stored one AND the ledger. `verify_fresh_process` repeats this in a new interpreter.
"""
from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys
import tempfile
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

from ..verify import load_state, save_state
from .closure import ClosureError, ClosureManifest, Verdict, env_items, json_digest

DEFAULT_EXCLUDE_REASON = "declared irrelevant to the kernel's bits"


def _canon(values: Mapping[str, Any]) -> dict:
    out = {}
    for k, v in values.items():
        a = np.array(v, copy=True)
        a.setflags(write=False)
        out[k] = a
    return out


def _probe_ok(y: np.ndarray, ref: np.ndarray, rtol: float, atol: float) -> dict:
    y = np.asarray(y, np.float64)
    ref = np.asarray(ref, np.float64)
    if y.shape != ref.shape:
        return {"ok": False, "reason": "shape"}
    finite = bool(np.isfinite(y).all() == np.isfinite(ref).all())
    d = np.abs(y - ref)
    lim = atol + rtol * np.abs(ref)
    bit = bool((y.view(np.uint64) == ref.view(np.uint64)).all()) if y.dtype == np.float64 else bool((y == ref).all())
    ok = finite and bool(np.all(d <= lim))
    return {"ok": ok, "bitwise": bit, "max_abs": float(d.max()) if d.size else 0.0,
            "n_bit_diff": int((y != ref).any(axis=-1).sum()) if y.ndim > 1 else int((y != ref).sum())}


class ProtectedComputation:
    def __init__(self, name: str, kernel: Callable, values: Mapping[str, Any], config: Mapping[str, Any],
                 protocol: Optional[Mapping[str, Any]] = None, code_files: Sequence[str] = (),
                 env_exclude: Optional[Mapping[str, str]] = None, tolerance: Optional[Mapping[str, float]] = None,
                 env_policy: str = "downgrade"):
        self.name = name
        self.kernel = kernel
        self.values = _canon(values)
        self.config = json.loads(json.dumps(dict(config)))           # canonical, detached copy
        self.protocol = {"dtype": "float64", "chunk": 8, "deps": ["numpy"], **dict(protocol or {})}
        self.code_files = [os.path.abspath(p) for p in code_files]
        self.env_exclude = dict(env_exclude or {})
        self.tolerance = {"rtol": 1e-12, "atol": 1e-300, **dict(tolerance or {})}
        self.env_policy = env_policy
        self.probes: Optional[np.ndarray] = None
        self.ref: Optional[np.ndarray] = None
        self.manifest: Optional[ClosureManifest] = None
        self.verify_always = True
        self.last_verdict: Optional[Verdict] = None
        self.n_served = 0

    # ---------------------------------------------------------------------------------------------------------------
    def _env(self) -> dict:
        """Environment closure items, scoped to the kernel's declared dependencies (protocol["deps"], default
        ["numpy"]). Thread pools are kept only if their shared library belongs to a declared dependency (numpy's
        BLAS lives in numpy.libs, scipy's in scipy.libs, torch's OpenMP in torch/lib): which OTHER libraries happen to
        be loaded in the serving process is not part of the kernel's closure. (Found by the coordinator's xdist run:
        scipy's OpenBLAS pool, loaded in the test worker but not in the fresh child, downgraded a bitwise-identical
        result to 'tolerance' — a false downgrade, never a silent pass.)"""
        env = env_items()
        deps = list(self.protocol.get("deps", ["numpy"]))
        pools = {}
        try:
            from threadpoolctl import threadpool_info
            for p in threadpool_info():
                pools[f"env:pool:{p.get('internal_api')}:{os.path.basename(p.get('filepath', ''))}"] = \
                    p.get("filepath", "")
        except Exception:  # pragma: no cover
            pass
        out = {}
        for k, v in env.items():
            if "torch" not in deps and k.startswith("env:torch"):
                continue
            if k.startswith("env:pool:"):
                path = pools.get(k.rstrip("+"), "")
                if not any(f"{os.sep}{d}" in path for d in deps):
                    continue
            if any(k == f"env:{e}" or k.startswith(f"env:{e}") for e in self.env_exclude):
                continue
            out[k] = v
        return out

    def build_manifest(self) -> ClosureManifest:
        env = {k[4:]: v for k, v in self._env().items()}
        m = ClosureManifest.build(self.values, {"config": self.config, "env_exclude": self.env_exclude,
                                                "tolerance": self.tolerance, "env_policy": self.env_policy},
                                  self.code_files, self.protocol, env=env, env_policy=self.env_policy,
                                  meta={"name": self.name})
        if self.probes is not None:
            m.items["probe:inputs"] = {"kind": "value", "digest": json_digest(_digest_arr(self.probes)),
                                       "policy": "fail"}
            m.items["probe:reference"] = {"kind": "value", "digest": json_digest(_digest_arr(self.ref)),
                                          "policy": "fail"}
        return m

    def raw(self, x: np.ndarray) -> np.ndarray:
        """Evaluate the kernel under the pinned protocol (fixed chunk shape, zero padding). No closure check."""
        dt = np.dtype(self.protocol["dtype"])
        x = np.ascontiguousarray(np.asarray(x, dt))
        c = int(self.protocol["chunk"])
        n = len(x)
        outs = []
        for s in range(0, n, c):
            blk = x[s:s + c]
            if len(blk) < c:
                pad = np.zeros((c - len(blk),) + blk.shape[1:], dt)
                blk = np.concatenate([blk, pad], 0)
            y = np.asarray(self.kernel(self.values, self.config, blk))
            outs.append(y[:min(c, n - s)])
        if not outs:
            return np.zeros((0,), dt)
        return np.concatenate(outs, 0)

    def seal(self, probes: np.ndarray) -> ClosureManifest:
        """Register probe inputs, compute reference outputs and commit the manifest."""
        self.probes = np.array(probes, copy=True)
        self.probes.setflags(write=False)
        self.ref = np.array(self.raw(self.probes), copy=True)
        self.ref.setflags(write=False)
        self.manifest = self.build_manifest()
        return self.manifest

    def check(self) -> Verdict:
        if self.manifest is None:
            raise ClosureError(Verdict("refused", {}, [], [], ["not sealed"]))
        cur = self.build_manifest()
        v = self.manifest.verify(cur)
        if v.level == "refused" and v.changed and all(k == "env" for k in v.changed.values()) and not v.missing:
            pc = _probe_ok(self.raw(self.probes), self.ref, self.tolerance["rtol"], self.tolerance["atol"])
            v = self.manifest.verify(cur, probe_check=pc)
        self.last_verdict = v
        return v

    def serve(self, x: np.ndarray) -> tuple:
        v = self.check() if (self.verify_always or self.last_verdict is None) else self.last_verdict
        if v.refused:
            raise ClosureError(v)
        self.n_served += 1
        return self.raw(x), v.level

    # ---------------------------------------------------------------------------------------------------------------
    def state(self) -> dict:
        return {"name": self.name, "values": {k: np.array(v) for k, v in self.values.items()},
                "config_json": json.dumps(self.config, sort_keys=True), "protocol_json": json.dumps(self.protocol),
                "env_exclude_json": json.dumps(self.env_exclude, sort_keys=True),
                "tolerance_json": json.dumps(self.tolerance, sort_keys=True), "env_policy": self.env_policy,
                "code_files_json": json.dumps([os.path.relpath(p, _src_root()) for p in self.code_files]),
                "probes": np.array(self.probes), "ref": np.array(self.ref),
                "manifest_json": json.dumps(self.manifest.to_json(), sort_keys=True)}

    def save(self, path: str, ledger: Optional[str] = None) -> str:
        digest = save_state(self.state(), path)
        if ledger:
            append_ledger(ledger, {"name": self.name, "state_sha256": digest,
                                   "manifest_digest": self.manifest.digest()})
        return digest

    @staticmethod
    def load(path: str, kernel: Callable, ledger: Optional[str] = None) -> "ProtectedComputation":
        """Load and verify (raises ClosureError / StateCorruptionError on any failure; never returns a computation
        whose closure differs from the committed one except through an explicit tolerance downgrade)."""
        sd = load_state(path, verify=True)
        files = [os.path.join(_src_root(), p) for p in json.loads(sd["code_files_json"])]
        pc = ProtectedComputation(sd["name"], kernel, sd["values"], json.loads(sd["config_json"]),
                                  json.loads(sd["protocol_json"]), files, json.loads(sd["env_exclude_json"]),
                                  json.loads(sd["tolerance_json"]), sd["env_policy"])
        stored = ClosureManifest.from_json(json.loads(sd["manifest_json"]))
        if ledger is not None:
            ok = any(e.get("name") == pc.name and e.get("manifest_digest") == stored.digest()
                     for e in read_ledger(ledger))
            if not ok:
                raise ClosureError(Verdict("refused", {}, [], [], ["manifest digest not in the lineage ledger "
                                                                   "(state forged or ledger missing)"]))
        pc.probes = np.array(sd["probes"])
        pc.probes.setflags(write=False)
        pc.ref = np.array(sd["ref"])
        pc.ref.setflags(write=False)
        pc.manifest = stored
        v = pc.check()
        if v.refused:
            raise ClosureError(v)
        return pc


def _digest_arr(a) -> str:
    from ..verify import array_digest
    return array_digest(np.asarray(a))


def _src_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def append_ledger(path: str, entry: Mapping) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps(dict(entry), sort_keys=True) + "\n")
        fcntl.flock(f, fcntl.LOCK_UN)


def read_ledger(path: str) -> list:
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


# ---------------------------------------------------------------------------------------------------------------------
# Fresh-process verification
# ---------------------------------------------------------------------------------------------------------------------
_CHILD = r"""
import json, sys, numpy as np
sys.path.insert(0, {src!r})
from clr.protect.guard import ProtectedComputation
from clr.verify import resolve_ref
kernel = resolve_ref({kref!r})
out = {{"ok": False}}
try:
    pc = ProtectedComputation.load({path!r}, kernel, ledger={ledger!r})
    x = np.load({xpath!r})
    y, level = pc.serve(x)
    np.save({ypath!r}, y)
    out = {{"ok": True, "level": level, "changed": sorted(pc.last_verdict.changed),
           "reasons": pc.last_verdict.reasons}}
except Exception as e:
    out = {{"ok": False, "error": type(e).__name__ + ": " + str(e)[:500]}}
print("RESULT " + json.dumps(out))
"""


def verify_fresh_process(path: str, kernel_ref: str, x: np.ndarray, ref_out: np.ndarray,
                         ledger: Optional[str] = None, env: Optional[Mapping[str, str]] = None,
                         python_flags: Sequence[str] = (), timeout: float = 300.0) -> dict:
    """Load the saved computation in a NEW interpreter, serve x, compare with ref_out bitwise.
    Returns {"served", "level", "bitwise", "max_abs", "error"}; env lets a test perturb the child's environment
    (thread counts, NPY_DISABLE_CPU_FEATURES); python_flags e.g. ["-O"]."""
    with tempfile.TemporaryDirectory() as td:
        xpath, ypath = os.path.join(td, "x.npy"), os.path.join(td, "y.npy")
        np.save(xpath, np.asarray(x))
        code = _CHILD.format(src=_src_root(), kref=kernel_ref, path=os.path.abspath(path),
                             ledger=None if ledger is None else os.path.abspath(ledger), xpath=xpath, ypath=ypath)
        e = dict(os.environ)
        e.update(env or {})
        p = subprocess.run([sys.executable, *python_flags, "-c", code], capture_output=True, text=True, env=e,
                           timeout=timeout)
        line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
        if not line:
            return {"served": False, "error": (p.stderr or p.stdout)[-500:]}
        r = json.loads(line[-1][7:])
        if not r.get("ok"):
            return {"served": False, "error": r.get("error")}
        y = np.load(ypath)
        bit = bool(y.shape == ref_out.shape and (y.view(np.uint8) == np.asarray(ref_out).view(np.uint8)).all())
        return {"served": True, "level": r["level"], "bitwise": bit, "changed": r.get("changed"),
                "reasons": r.get("reasons"),
                "max_abs": float(np.max(np.abs(y - ref_out))) if y.shape == ref_out.shape else float("inf")}
