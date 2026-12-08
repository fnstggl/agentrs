"""Retention verification for protected computations (RET-G).

DIRECTIVE Part 1 §7 (formal retention invariant for immutable pathways), §16 step 9 (independently verify which
parameters changed), §17 (exact or deterministically equivalent behaviour of immutable pathways), Part 3 Q10.
Definitions and theorems: theory/RETENTION_GUARANTEES.md.

A *protected computation* P = (name, fn, probe inputs X, reference outputs Y0 = fn(model, X), dependency closure).
The verifier checks two different things and reports them separately:

  * the CONCLUSION of the retention theorem on the probes: bits(fn(model, X)[i]) == bits(Y0[i]) for every probe i
    (or, for computations registered with a `Tolerance`, |difference| within the declared bound);
  * the PREMISES of the theorem (theory Thm 1): every hash in the dependency closure is unchanged — parameters read by
    fn (per state-dict leaf), source files of fn and of the model class, the evaluation protocol (batching, probe
    dtype), the probe inputs, user-declared extra dependencies (feature maps, normalisers, encoder version, router
    state ...) and the numerical environment (library versions, BLAS kernel/arch, thread counts, ISA, FTZ/DAZ).

Outputs identical + premises unchanged    -> RETAINED (guaranteed for the whole domain by Thm 1, observed on probes)
Outputs identical + some premise changed  -> RETAINED_ON_PROBES_ONLY (no by-construction guarantee off the probes)
Outputs differ    + premises unchanged    -> VIOLATION_WITH_UNCHANGED_CLOSURE (closure incomplete, nondeterminism or
                                             hardware fault: the theorem's assumptions are broken — investigate)
Outputs differ    + some premise changed  -> FAIL with the list of changed dependencies

Also: bit-exact, checksummed state serialisation (`save_state` / `load_state`, no pickle), verification in a FRESH
PROCESS from a saved state (`RetentionVerifier.verify_fresh_process`), an update gate that verifies after every
update and can roll back (`GuardedLearner`), and a parameter differ (`param_diff`).

Run `python -m clr.verify env` to print the numerical-environment fingerprint.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import importlib
import inspect
import json
import os
import platform
import subprocess
import sys
import sysconfig
import tempfile
import time
import uuid
from typing import Any, Callable, Mapping, Optional, Sequence, Union

import numpy as np

SRC_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))      # .../research/continual_learning/src
RESEARCH_ROOT = os.path.dirname(SRC_ROOT)                                    # .../research/continual_learning

ENV_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_CBWR", "MKL_ENABLE_INSTRUCTIONS",
            "MKL_DEBUG_CPU_TYPE", "OPENBLAS_CORETYPE", "ATEN_CPU_CAPABILITY", "KMP_DETERMINISTIC_REDUCTION",
            "OMP_DYNAMIC", "MKL_DYNAMIC", "PYTHONHASHSEED", "NPY_DISABLE_CPU_FEATURES", "NPY_ENABLE_CPU_FEATURES")
CPU_FLAGS_OF_INTEREST = ("sse4_2", "avx", "avx2", "fma", "avx512f", "avx512dq", "avx512bw", "avx512vl",
                         "avx512_vnni", "avx512_bf16", "amx_tile", "amx_bf16", "f16c")


class StateCorruptionError(RuntimeError):
    """A saved state or verifier bundle does not match its recorded checksums."""


class RetentionError(RuntimeError):
    """Raised by GuardedLearner(policy='raise') when an update breaks a protected computation."""

    def __init__(self, report: "RetentionReport"):
        super().__init__(report.summary())
        self.report = report


# =====================================================================================================================
# Canonical hashing of arrays, tensors and nested state
# =====================================================================================================================
def _is_tensor(x: Any) -> bool:
    t = sys.modules.get("torch")
    return t is not None and isinstance(x, t.Tensor)


def _tensor_bytes(t: Any) -> bytes:
    import torch
    t = t.detach().cpu().contiguous()
    return t.reshape(-1).view(torch.uint8).numpy().tobytes()


def as_numpy(x: Any) -> np.ndarray:
    """Numpy view of an output. bfloat16 tensors are upcast to float32 (exact and injective, so bitwise equality of
    the upcast is equivalent to bitwise equality of the original)."""
    if _is_tensor(x):
        import torch
        t = x.detach().cpu()
        if t.dtype == torch.bfloat16:
            t = t.float()
        return np.ascontiguousarray(t.numpy())
    a = np.asarray(x)
    if a.dtype == object:
        raise TypeError("object arrays are not supported by the retention verifier")
    return np.ascontiguousarray(a)


def array_digest(a: Any) -> str:
    """sha256 over (library, dtype, shape, raw bytes). Two arrays have the same digest iff they are bit-identical
    (up to a sha256 collision) and have the same dtype and shape."""
    h = hashlib.sha256()
    if _is_tensor(a):
        h.update(f"pt|{a.dtype}|{tuple(a.shape)}|".encode())
        h.update(_tensor_bytes(a))
    else:
        a = np.ascontiguousarray(np.asarray(a))
        if a.dtype == object:
            raise TypeError("object arrays cannot be hashed canonically")
        h.update(f"np|{a.dtype.str}|{a.shape}|".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def row_digests(a: np.ndarray) -> list[str]:
    a = np.ascontiguousarray(a)
    return [hashlib.sha256(a[i].tobytes()).hexdigest() for i in range(a.shape[0])]


def _leaf_digest(v: Any) -> str:
    if _is_tensor(v) or isinstance(v, (np.ndarray, np.generic)):
        return array_digest(v)
    if isinstance(v, bool):
        s = f"b:{v}"
    elif isinstance(v, int):
        s = f"i:{v}"
    elif isinstance(v, float):
        s = f"f:{v.hex()}"
    elif isinstance(v, str):
        s = f"s:{v}"
    elif isinstance(v, bytes):
        s = f"y:{v.hex()}"
    elif v is None:
        s = "n"
    elif isinstance(v, _Empty):
        s = f"e:{v.kind}"
    else:
        raise TypeError(f"unsupported state leaf of type {type(v).__name__}; use arrays/tensors/scalars/str/None")
    return hashlib.sha256(s.encode()).hexdigest()


@dataclasses.dataclass(frozen=True)
class _Empty:
    kind: str           # "dict" | "list" | "tuple"


def flatten_tree(obj: Any, prefix: str = "") -> dict[str, Any]:
    """Nested dict/list/tuple -> {key path: leaf}. Dict keys join with '.', sequence indices as '[i]'."""
    out: dict[str, Any] = {}

    def rec(o: Any, p: str) -> None:
        if isinstance(o, Mapping):
            if not o:
                out[p] = _Empty("dict")
            for k, v in o.items():
                rec(v, f"{p}.{k}" if p else str(k))
        elif isinstance(o, (list, tuple)):
            if not o:
                out[p] = _Empty(type(o).__name__)
            for i, v in enumerate(o):
                rec(v, f"{p}[{i}]")
        else:
            out[p] = o

    rec(obj, prefix)
    return out


def _digest_lines(items: Mapping[str, str]) -> str:
    h = hashlib.sha256()
    for k in sorted(items):
        h.update(f"{k}\t{items[k]}\n".encode())
    return h.hexdigest()


def tree_digest(obj: Any) -> str:
    """Canonical digest of a nested state (order of dict insertion does not matter, values and structure do)."""
    return _digest_lines({k: _leaf_digest(v) for k, v in flatten_tree(obj).items()})


def snapshot_state(sd: Any) -> Any:
    """Deep copy of a state dict. Needed because many learners return LIVE references (AnalyticLearner returns its
    S matrix, which `observe` mutates in place): a 'before' state taken without copying silently equals 'after'."""
    return copy.deepcopy(sd)


# =====================================================================================================================
# ULP distance
# =====================================================================================================================
def _ordered_ints(a: np.ndarray) -> np.ndarray:
    it = {8: np.int64, 4: np.int32, 2: np.int16}[a.dtype.itemsize]
    i = np.ascontiguousarray(a).view(it).astype(np.int64)
    m = np.int64(np.iinfo(it).min)
    return np.where(i < 0, m - i, i)            # monotone in the float order; +0 and -0 both map to 0


def ulp_distance(a: Any, b: Any) -> np.ndarray:
    """Elementwise number of representable floats between a and b (same float dtype). 0 for bit-identical values and
    for (+0, -0). NaN vs anything non-identical saturates at int64 max."""
    a, b = as_numpy(a), as_numpy(b)
    if a.dtype != b.dtype or a.dtype.kind != "f" or a.shape != b.shape:
        raise ValueError("ulp_distance needs two float arrays of identical dtype and shape")
    ka, kb = _ordered_ints(a), _ordered_ints(b)
    big = np.iinfo(np.int64).max
    same = (ka >= 0) == (kb >= 0)
    d = np.empty(ka.shape, np.int64)
    d[same] = np.abs(ka[same] - kb[same])
    opp = ~same
    if opp.any():
        s = np.abs(ka[opp]).astype(np.uint64) + np.abs(kb[opp]).astype(np.uint64)
        d[opp] = np.minimum(s, np.uint64(big)).astype(np.int64)
    nan = np.isnan(a) | np.isnan(b)
    if nan.any():
        bits_equal = (np.ascontiguousarray(a).view(np.uint8).reshape(*a.shape, -1)
                      == np.ascontiguousarray(b).view(np.uint8).reshape(*b.shape, -1)).all(axis=-1)
        d[nan & ~bits_equal] = big
        d[nan & bits_equal] = 0
    return d


# =====================================================================================================================
# Numerical environment fingerprint (part of every closure)
# =====================================================================================================================
def _cpu_info() -> dict:
    model, flags = platform.processor() or "unknown", set()
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name") and model in ("unknown", "x86_64", ""):
                    model = line.split(":", 1)[1].strip()
                elif line.startswith("flags"):
                    flags = set(line.split(":", 1)[1].split())
                    break
    except OSError:
        pass
    return {"cpu_model": model, "cpu_flags_sha": hashlib.sha256(" ".join(sorted(flags)).encode()).hexdigest()[:16],
            "cpu_flags": ",".join(f for f in CPU_FLAGS_OF_INTEREST if f in flags)}


_CPU_CACHE: Optional[dict] = None


def numerical_env(threadpools: bool = True) -> dict:
    """Everything outside the model that can change the bits of a floating-point result on CPU (flat str -> str).

    Recorded: interpreter and library versions, BLAS build and runtime kernel ('architecture' reported by
    threadpoolctl, e.g. SkylakeX vs Haswell for OpenBLAS), thread counts per thread pool, relevant environment
    variables (MKL_CBWR, OPENBLAS_CORETYPE, ATEN_CPU_CAPABILITY ...), CPU model and ISA flags, torch dispatch
    capability and determinism flags (only if torch is already imported), and whether subnormals survive (FTZ/DAZ).
    """
    global _CPU_CACHE
    import numpy
    env: dict[str, str] = {"python": sys.version.split()[0], "machine": platform.machine(),
                           "system": platform.system(), "numpy": numpy.__version__}
    try:
        import scipy
        env["scipy"] = scipy.__version__
    except Exception:  # pragma: no cover
        pass
    try:
        blas = numpy.show_config(mode="dicts")["Build Dependencies"]["blas"]
        env["numpy_blas"] = f"{blas.get('name')}-{blas.get('version')}"
    except Exception:  # pragma: no cover
        pass
    try:   # numpy's runtime SIMD dispatch targets actually enabled (np.exp etc. differ between them)
        from numpy._core._multiarray_umath import __cpu_dispatch__, __cpu_features__
        env["numpy_dispatch"] = ",".join(t for t in __cpu_dispatch__ if __cpu_features__.get(t))
    except Exception:  # pragma: no cover
        pass
    if _CPU_CACHE is None:
        _CPU_CACHE = _cpu_info()
    env.update(_CPU_CACHE)
    for k in ENV_VARS:
        env[f"env:{k}"] = os.environ.get(k, "")
    tiny64 = np.array([5e-324]) * np.array([1.0])
    tiny32 = np.array([1e-45], np.float32) * np.array([1.0], np.float32)
    env["subnormals_preserved"] = str(bool(tiny64[0] != 0) and bool(tiny32[0] != 0))
    if threadpools:
        try:
            from threadpoolctl import threadpool_info
            for p in sorted(threadpool_info(), key=lambda p: (p.get("internal_api", ""),
                                                               os.path.basename(p.get("filepath", "")))):
                key = f"pool:{p.get('internal_api')}:{os.path.basename(p.get('filepath', ''))}"
                while key in env:
                    key += "+"
                env[key] = f"v={p.get('version')} arch={p.get('architecture', '')} threads={p.get('num_threads')}"
        except Exception:  # pragma: no cover
            pass
    torch = sys.modules.get("torch")
    if torch is not None:
        env["torch"] = torch.__version__
        env["torch_threads"] = str(torch.get_num_threads())
        env["torch_deterministic"] = str(torch.are_deterministic_algorithms_enabled())
        env["torch_default_dtype"] = str(torch.get_default_dtype())
        try:
            env["torch_cpu_capability"] = str(torch.backends.cpu.get_cpu_capability())
        except Exception:  # pragma: no cover
            pass
        env["torch_mkldnn"] = str(torch.backends.mkldnn.is_available() and torch.backends.mkldnn.enabled)
    return env


# =====================================================================================================================
# Bit-exact, checksummed state serialisation (no pickle)
# =====================================================================================================================
STATE_FORMAT = "clr-state-v1"


def save_state(state: Mapping, path: str) -> str:
    """Write a nested state dict (numpy arrays, torch tensors of any dtype, python scalars, str, None, lists, dicts)
    to one .npz file without pickle. Each array carries its sha256 (checked on load); the zip container adds CRC32;
    a sidecar `<path>.sha256` holds the digest of the whole file. Atomic (write to temp + rename).
    Returns the file's sha256."""
    arrays: dict[str, np.ndarray] = {}

    def enc(o: Any) -> Any:
        if isinstance(o, Mapping):
            items = []
            for k, v in o.items():
                if isinstance(k, bool) or not isinstance(k, (str, int)):
                    raise TypeError(f"state dict keys must be str or int, got {type(k).__name__}")
                items.append([("s" if isinstance(k, str) else "i"), str(k), enc(v)])
            return {"t": "dict", "items": items}
        if isinstance(o, (list, tuple)):
            return {"t": type(o).__name__, "v": [enc(v) for v in o]}
        if _is_tensor(o):
            name = f"a{len(arrays)}"
            arrays[name] = np.frombuffer(_tensor_bytes(o), np.uint8)
            return {"t": "pt", "ref": name, "dtype": str(o.dtype), "shape": list(o.shape), "sha": array_digest(o)}
        if isinstance(o, (np.ndarray, np.generic)):
            a = np.asarray(o)
            if a.dtype == object:
                raise TypeError("object arrays cannot be saved without pickle")
            name = f"a{len(arrays)}"
            arrays[name] = a
            return {"t": "np" if isinstance(o, np.ndarray) else "npscalar", "ref": name, "sha": array_digest(a)}
        if isinstance(o, bool):
            return {"t": "bool", "v": o}
        if isinstance(o, int):
            return {"t": "int", "v": str(o)}
        if isinstance(o, float):
            return {"t": "float", "v": o.hex()}
        if isinstance(o, str):
            return {"t": "str", "v": o}
        if o is None:
            return {"t": "none"}
        raise TypeError(f"unsupported state leaf of type {type(o).__name__}")

    meta = {"format": STATE_FORMAT, "tree": enc(state)}
    arrays["__meta__"] = np.frombuffer(json.dumps(meta).encode(), np.uint8)
    tmp = f"{path}.tmp-{uuid.uuid4().hex[:8]}"
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)
    digest = file_sha256(path)
    with open(path + ".sha256", "w") as f:
        f.write(digest + "\n")
    return digest


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_state(path: str, verify: bool = True) -> dict:
    """Inverse of save_state. With verify=True the whole-file digest (if the sidecar exists) and every per-array
    digest are checked; any mismatch raises StateCorruptionError (zip CRC errors propagate as such too)."""
    if verify and os.path.exists(path + ".sha256"):
        with open(path + ".sha256") as f:
            want = f.read().strip()
        if file_sha256(path) != want:
            raise StateCorruptionError(f"{path}: file sha256 does not match its .sha256 sidecar")
    try:
        z = np.load(path, allow_pickle=False)
    except Exception as e:  # zip structure damaged
        raise StateCorruptionError(f"{path}: cannot open ({e})") from e
    with z:
        try:
            meta = json.loads(z["__meta__"].tobytes().decode())
        except Exception as e:
            raise StateCorruptionError(f"{path}: metadata unreadable ({e})") from e
        if meta.get("format") != STATE_FORMAT:
            raise StateCorruptionError(f"{path}: unknown format {meta.get('format')}")

        def arr(ref: str) -> np.ndarray:
            try:
                return z[ref]
            except Exception as e:  # CRC failure inside the zip member
                raise StateCorruptionError(f"{path}: array {ref} unreadable ({e})") from e

        def dec(n: dict) -> Any:
            t = n["t"]
            if t == "dict":
                return {(k if kt == "s" else int(k)): dec(v) for kt, k, v in n["items"]}
            if t in ("list", "tuple"):
                seq = [dec(v) for v in n["v"]]
                return seq if t == "list" else tuple(seq)
            if t in ("np", "npscalar"):
                a = arr(n["ref"])
                if verify and array_digest(a) != n["sha"]:
                    raise StateCorruptionError(f"{path}: array {n['ref']} digest mismatch")
                return a if t == "np" else a[()]
            if t == "pt":
                import torch
                raw = arr(n["ref"])
                dt = getattr(torch, n["dtype"].split(".", 1)[1])
                ten = torch.from_numpy(raw.copy()).view(dt).reshape(n["shape"])
                if verify and array_digest(ten) != n["sha"]:
                    raise StateCorruptionError(f"{path}: tensor {n['ref']} digest mismatch")
                return ten
            if t == "bool":
                return bool(n["v"])
            if t == "int":
                return int(n["v"])
            if t == "float":
                return float.fromhex(n["v"])
            if t == "str":
                return n["v"]
            if t == "none":
                return None
            raise StateCorruptionError(f"{path}: unknown node type {t}")

        return dec(meta["tree"])


# =====================================================================================================================
# Callables by reference (needed to re-create a computation in a fresh process)
# =====================================================================================================================
def callable_ref(fn: Callable) -> Optional[str]:
    mod, qn = getattr(fn, "__module__", None), getattr(fn, "__qualname__", None)
    if not mod or not qn or "<" in qn or mod == "__main__":
        return None
    try:
        if resolve_ref(f"{mod}:{qn}") is fn:
            return f"{mod}:{qn}"
    except Exception:
        return None
    return None


def resolve_ref(ref: str) -> Any:
    mod, _, qn = ref.partition(":")
    obj: Any = importlib.import_module(mod)
    for part in qn.split("."):
        obj = getattr(obj, part)
    return obj


# Standard evaluation functions and dependency extractors (importable, hence usable in a fresh process) -------------
def call_predict(model: Any, x: np.ndarray) -> Any:
    """fn for Learner-protocol models: model.predict(x)."""
    return model.predict(x)


def call_module(model: Any, x: np.ndarray) -> Any:
    """fn for torch nn.Modules: model(x) under no_grad (input converted with torch.as_tensor, dtype preserved)."""
    import torch
    with torch.no_grad():
        return model(torch.as_tensor(x))


def call_route(model: Any, x: np.ndarray) -> Any:
    """fn for the routing decision of a modular model: model.route(x) (protect routing, theory Thm 4)."""
    return model.route(x)


def dep_feature_map(model: Any) -> Any:
    """Extra dependency: the feature map's config incl. its content hash (AnalyticLearner / FeatureMap)."""
    return model.fmap.config()


def analytic_learner_from_state(sd: dict) -> Any:
    """Factory for fresh-process verification of clr.analytic.AnalyticLearner states."""
    from .analytic import AnalyticLearner, FeatureMap
    fm = FeatureMap.from_config(sd["fmap"])
    st = sd["stats"]
    learner = AnalyticLearner(fm, int(sd["out_dim"]), lam=float(st["lam"]), gamma=float(st["gamma"]),
                              classification=bool(sd["classification"]), name=sd["name"])
    learner.load_state_dict(sd)
    return learner


# =====================================================================================================================
# Protected computations
# =====================================================================================================================
@dataclasses.dataclass
class Tolerance:
    """Tolerance-based retention (theory Def 3b). An element passes if |y - y0| <= atol + rtol*|y0| OR its ulp
    distance <= max_ulp; a probe passes if all its elements pass. Default (all zero) = bitwise up to signed zero."""
    atol: float = 0.0
    rtol: float = 0.0
    max_ulp: int = 0

    def rows_ok(self, out: np.ndarray, ref: np.ndarray) -> np.ndarray:
        n = out.shape[0]
        if out.dtype.kind in "fc":
            o, r = out.astype(np.float64).reshape(n, -1), ref.astype(np.float64).reshape(n, -1)
            with np.errstate(invalid="ignore"):
                ok = np.abs(o - r) <= self.atol + self.rtol * np.abs(r)
            ok |= (np.isnan(o) & np.isnan(r))
            if out.dtype.kind == "f" and out.dtype == ref.dtype:
                ok |= (ulp_distance(out, ref).reshape(n, -1) <= self.max_ulp)
            return ok.all(axis=1)
        return (out.reshape(n, -1) == ref.reshape(n, -1)).all(axis=1)


def _is_third_party(path: str) -> bool:
    p = os.path.realpath(path)
    paths = sysconfig.get_paths()
    roots = {os.path.realpath(paths[k]) for k in ("stdlib", "platstdlib", "purelib", "platlib") if k in paths}
    return any(p.startswith(r + os.sep) for r in roots) or "site-packages" in p


def _rel(path: str) -> str:
    p = os.path.realpath(path)
    return os.path.relpath(p, RESEARCH_ROOT) if p.startswith(RESEARCH_ROOT + os.sep) else p


def _code_files(fn: Callable, model: Any, extra: Sequence[str] = ()) -> dict[str, str]:
    files = set()
    for obj in [fn, *type(model).__mro__]:
        try:
            f = inspect.getsourcefile(obj)
        except (TypeError, OSError):
            continue
        if f and os.path.exists(f) and not _is_third_party(f):
            files.add(os.path.realpath(f))
    files.update(os.path.realpath(f) for f in extra)
    return {_rel(f): file_sha256(f) for f in sorted(files)}


def _state_of(model: Any) -> Optional[Mapping]:
    sd = getattr(model, "state_dict", None)
    return sd() if callable(sd) else None


def _select(flat: dict[str, Any], keys: Optional[Sequence[str]]) -> dict[str, Any]:
    if not keys:
        return flat
    return {k: v for k, v in flat.items()
            if any(k == p or k.startswith(p + ".") or k.startswith(p + "[") for p in keys)}


@dataclasses.dataclass
class ProtectedComputation:
    """P = (name, fn, probes X ⊂ D, reference Y0 = fn(model_t0, X), closure). `domain` documents D in words: the
    probes are a finite sample of D used for verification; the by-construction guarantee is about D."""
    name: str
    fn: Optional[Callable]
    fn_ref: Optional[str]
    probes: np.ndarray
    reference: np.ndarray
    row_digests: list[str]
    out_digest: str
    deps: dict
    batch_size: Optional[int] = None
    tolerance: Optional[Tolerance] = None
    param_keys: Optional[list[str]] = None
    extra_deps: dict = dataclasses.field(default_factory=dict)       # name -> (callable or None, ref or None)
    code_files_extra: list[str] = dataclasses.field(default_factory=list)
    domain: str = ""
    created: float = 0.0

    # -- evaluation under the registered protocol ---------------------------------------------------------------
    def evaluate(self, model: Any) -> np.ndarray:
        if self.fn is None:
            raise RuntimeError(f"computation {self.name!r}: fn not available (not importable: {self.fn_ref})")
        X = self.probes
        if self.batch_size is None:
            return as_numpy(self.fn(model, X))
        parts = [as_numpy(self.fn(model, X[i:i + self.batch_size])) for i in range(0, len(X), self.batch_size)]
        return np.ascontiguousarray(np.concatenate(parts, axis=0))

    def dependency_snapshot(self, model: Any, env: Optional[dict] = None) -> dict:
        deps: dict[str, dict] = {}
        sd = _state_of(model)
        if sd is not None:
            leaves = {k: _leaf_digest(v) for k, v in _select(flatten_tree(sd), self.param_keys).items()}
            deps["params"] = {"digest": _digest_lines(leaves), "leaves": leaves}
        if self.fn is not None:
            files = _code_files(self.fn, model, self.code_files_extra)
            deps["code"] = {"digest": _digest_lines(files), "files": files}
        env = env if env is not None else numerical_env()
        deps["env"] = {"digest": _digest_lines(env), "values": env}
        deps["probes"] = {"digest": array_digest(self.probes)}
        proto = {"fn_ref": str(self.fn_ref), "batch_size": str(self.batch_size), "probe_dtype": self.probes.dtype.str,
                 "probe_shape": str(self.probes.shape)}
        deps["protocol"] = {"digest": _digest_lines(proto), "values": proto}
        for name, (f, ref) in self.extra_deps.items():
            if f is None:
                deps[f"extra:{name}"] = {"digest": "unavailable", "ref": ref}
            else:
                deps[f"extra:{name}"] = {"digest": tree_digest(f(model)), "ref": ref}
        return deps


def _dep_changes(old: dict, new: dict) -> dict[str, list[str]]:
    """Per dependency: [] if unchanged, else a list of what changed (leaf keys / files / env keys)."""
    ch: dict[str, list[str]] = {}
    for name in sorted(set(old) | set(new)):
        o, n = old.get(name), new.get(name)
        if o is None or n is None:
            ch[name] = ["(dependency added)" if o is None else "(dependency missing)"]
            continue
        if n.get("digest") == "unavailable":
            ch[name] = ["(cannot be recomputed in this process: extra dependency not importable)"]
            continue
        if o["digest"] == n["digest"]:
            continue
        sub_o = o.get("leaves") or o.get("files") or o.get("values")
        sub_n = n.get("leaves") or n.get("files") or n.get("values")
        if isinstance(sub_o, dict) and isinstance(sub_n, dict):
            det = []
            for k in sorted(set(sub_o) | set(sub_n)):
                if k not in sub_o:
                    det.append(f"+{k}")
                elif k not in sub_n:
                    det.append(f"-{k}")
                elif sub_o[k] != sub_n[k]:
                    det.append(f"{k}: {sub_o[k]} -> {sub_n[k]}" if name in ("env", "protocol") else k)
            ch[name] = det or ["digest"]
        else:
            ch[name] = ["digest"]
    return ch


@dataclasses.dataclass
class ComputationCheck:
    name: str
    status: str                 # BITWISE | WITHIN_TOL | FAIL
    verdict: str                # RETAINED | RETAINED_ON_PROBES_ONLY | VIOLATION_WITH_UNCHANGED_CLOSURE | FAIL | ...
    n_probes: int
    n_bitwise_equal: int
    n_value_equal: int          # equal as numbers (differs from bitwise only for signed zeros / NaN payloads)
    n_within_tol: int
    shape_ok: bool
    dtype_ok: bool
    max_abs: float
    max_ulp: int
    mismatched: list[int]       # first (up to 20) probe indices whose output bits changed
    dep_changes: dict[str, list[str]]
    reference_intact: bool = True

    def line(self) -> str:
        deps = ", ".join(f"{k}[{len(v)}]" for k, v in self.dep_changes.items()) or "none"
        return (f"{self.name}: {self.verdict} ({self.status}) bitwise {self.n_bitwise_equal}/{self.n_probes}, "
                f"max_abs={self.max_abs:.3g}, max_ulp={self.max_ulp}, changed deps: {deps}")


@dataclasses.dataclass
class RetentionReport:
    mode: str
    pid: int
    time: float
    checks: list[ComputationCheck]
    env: dict

    @property
    def outputs_ok(self) -> bool:
        return all(c.status != "FAIL" for c in self.checks)

    @property
    def closure_ok(self) -> bool:
        return all(not c.dep_changes for c in self.checks)

    @property
    def ok(self) -> bool:
        return self.outputs_ok

    def check(self, name: str) -> ComputationCheck:
        return next(c for c in self.checks if c.name == name)

    def summary(self) -> str:
        head = f"[{self.mode} pid={self.pid}] outputs_ok={self.outputs_ok} closure_ok={self.closure_ok}"
        return "\n".join([head] + ["  " + c.line() for c in self.checks])

    def to_json(self) -> dict:
        return {"mode": self.mode, "pid": self.pid, "time": self.time, "env": self.env,
                "checks": [dataclasses.asdict(c) for c in self.checks]}

    @staticmethod
    def from_json(d: dict) -> "RetentionReport":
        return RetentionReport(d["mode"], d["pid"], d["time"], [ComputationCheck(**c) for c in d["checks"]], d["env"])


class RetentionVerifier:
    """Registry of protected computations + verification in-process, in a fresh process, and after every update.

    Typical use::

        ver = RetentionVerifier()
        ver.register("task3/predict", learner, X_probe, extra_deps={"fmap": dep_feature_map})
        ...  # learning elsewhere
        rep = ver.verify(learner)                       # in-process
        save_state(learner.state_dict(), "s.npz")
        rep2 = ver.verify_fresh_process("s.npz", analytic_learner_from_state)
    """

    def __init__(self) -> None:
        self.computations: dict[str, ProtectedComputation] = {}

    # -- registration --------------------------------------------------------------------------------------------
    def register(self, name: str, model: Any, probes: Any, fn: Callable = call_predict, *,
                 batch_size: Optional[int] = None, tolerance: Optional[Tolerance] = None,
                 param_keys: Optional[Sequence[str]] = None,
                 extra_deps: Optional[Mapping[str, Union[Callable, str]]] = None,
                 code_files: Sequence[str] = (), domain: str = "") -> ProtectedComputation:
        """Protect fn(model, ·) on `probes`. `param_keys`: state-dict key prefixes the computation reads (None = all
        of it; narrower = more learning allowed elsewhere, but you assert the computation reads nothing else).
        `extra_deps`: name -> callable(model) (or 'module:qualname') returning any hashable state the computation
        depends on that is not in the state dict (feature map, normaliser, encoder version, router state...)."""
        if name in self.computations:
            raise ValueError(f"computation {name!r} already registered")
        X = as_numpy(probes)
        extras = {}
        for k, f in (extra_deps or {}).items():
            if isinstance(f, str):
                extras[k] = (resolve_ref(f), f)
            else:
                extras[k] = (f, callable_ref(f))
        pc = ProtectedComputation(name=name, fn=fn, fn_ref=callable_ref(fn), probes=X,
                                  reference=np.empty(0), row_digests=[], out_digest="", deps={},
                                  batch_size=batch_size, tolerance=tolerance,
                                  param_keys=list(param_keys) if param_keys else None, extra_deps=extras,
                                  code_files_extra=[os.path.realpath(f) for f in code_files], domain=domain,
                                  created=time.time())
        Y = pc.evaluate(model)
        if Y.ndim == 0 or Y.shape[0] != X.shape[0]:
            raise ValueError("fn must return one output row per probe (first axis = probes)")
        pc.reference, pc.row_digests, pc.out_digest = Y.copy(), row_digests(Y), array_digest(Y)
        pc.deps = pc.dependency_snapshot(model)
        self.computations[name] = pc
        return pc

    def unprotect(self, name: str) -> ProtectedComputation:
        """Deliberate revision (theory §5): removing protection is an explicit, logged act, never a side effect."""
        return self.computations.pop(name)

    # -- verification --------------------------------------------------------------------------------------------
    def _check(self, pc: ProtectedComputation, model: Any, env: dict) -> ComputationCheck:
        ref = pc.reference
        ref_ok = row_digests(ref) == pc.row_digests if len(ref) else True
        out = pc.evaluate(model)
        n = len(pc.probes)
        shape_ok, dtype_ok = out.shape == ref.shape, out.dtype == ref.dtype
        n_bit = n_val = n_tol = 0
        max_abs, max_ulp, mism = float("inf"), int(np.iinfo(np.int64).max), list(range(min(n, 20)))
        if shape_ok:
            dig = row_digests(out) if dtype_ok else [""] * n
            bit = np.array([a == b for a, b in zip(dig, pc.row_digests)], bool)
            n_bit = int(bit.sum())
            mism = [int(i) for i in np.flatnonzero(~bit)[:20]]
            if out.dtype.kind in "fciub" and ref.dtype.kind in "fciub":
                o2, r2 = out.reshape(n, -1), ref.reshape(n, -1)
                with np.errstate(invalid="ignore"):
                    eq = (o2 == r2) | ((o2 != o2) & (r2 != r2))
                    diff = np.abs(o2.astype(np.float64) - r2.astype(np.float64)) if out.size else np.zeros(0)
                n_val = int(eq.all(axis=1).sum())
                finite = diff[np.isfinite(diff)] if diff.size else diff
                max_abs = float(finite.max()) if finite.size else (0.0 if diff.size == 0 else float("inf"))
                if np.isnan(diff).any() and n_val < n:
                    max_abs = float("inf")
                if dtype_ok and out.dtype.kind == "f":
                    max_ulp = int(ulp_distance(out, ref).max()) if out.size else 0
                elif n_bit == n:
                    max_ulp = 0
            else:
                n_val = n_bit
                max_abs = 0.0 if n_bit == n else float("inf")
                max_ulp = 0 if n_bit == n else max_ulp
            tol = pc.tolerance or Tolerance()
            n_tol = int(tol.rows_ok(out, ref).sum()) if (dtype_ok or out.dtype.kind in "fc") else n_bit
        if shape_ok and dtype_ok and n_bit == n:
            status = "BITWISE"
        elif shape_ok and pc.tolerance is not None and n_tol == n:
            status = "WITHIN_TOL"
        else:
            status = "FAIL"
        changes = _dep_changes(pc.deps, pc.dependency_snapshot(model, env))
        if not ref_ok:
            verdict = "REFERENCE_CORRUPTED"
            status = "FAIL"
        elif status != "FAIL":
            verdict = "RETAINED" if not changes else "RETAINED_ON_PROBES_ONLY"
        else:
            verdict = "VIOLATION_WITH_UNCHANGED_CLOSURE" if not changes else "FAIL"
        return ComputationCheck(pc.name, status, verdict, n, n_bit, n_val, n_tol, shape_ok, dtype_ok, max_abs,
                                max_ulp, mism, changes, ref_ok)

    def verify(self, model: Any, mode: str = "in-process", names: Optional[Sequence[str]] = None) -> RetentionReport:
        env = numerical_env()
        sel = [self.computations[n] for n in (names or list(self.computations))]
        return RetentionReport(mode, os.getpid(), time.time(), [self._check(pc, model, env) for pc in sel], env)

    # -- persistence of the verifier itself ----------------------------------------------------------------------
    def save(self, directory: str) -> None:
        os.makedirs(directory, exist_ok=True)
        reg = {"format": "clr-retention-bundle-v1", "computations": []}
        for i, pc in enumerate(self.computations.values()):
            fp, fr = f"c{i}.probes.npy", f"c{i}.reference.npy"
            np.save(os.path.join(directory, fp), pc.probes, allow_pickle=False)
            np.save(os.path.join(directory, fr), pc.reference, allow_pickle=False)
            reg["computations"].append({
                "name": pc.name, "fn_ref": pc.fn_ref, "batch_size": pc.batch_size,
                "tolerance": dataclasses.asdict(pc.tolerance) if pc.tolerance else None,
                "param_keys": pc.param_keys, "extra_deps": {k: r for k, (_, r) in pc.extra_deps.items()},
                "code_files_extra": pc.code_files_extra, "domain": pc.domain, "created": pc.created,
                "row_digests": pc.row_digests, "out_digest": pc.out_digest, "deps": pc.deps,
                "files": {"probes": fp, "reference": fr},
                "file_sha": {"probes": file_sha256(os.path.join(directory, fp)),
                             "reference": file_sha256(os.path.join(directory, fr))}})
        tmp = os.path.join(directory, f"registry.json.tmp-{uuid.uuid4().hex[:8]}")
        with open(tmp, "w") as f:
            json.dump(reg, f)
        os.replace(tmp, os.path.join(directory, "registry.json"))

    @staticmethod
    def load(directory: str) -> "RetentionVerifier":
        with open(os.path.join(directory, "registry.json")) as f:
            reg = json.load(f)
        ver = RetentionVerifier()
        for c in reg["computations"]:
            for k in ("probes", "reference"):
                if file_sha256(os.path.join(directory, c["files"][k])) != c["file_sha"][k]:
                    raise StateCorruptionError(f"bundle file {c['files'][k]} ({c['name']}) checksum mismatch")
            X = np.load(os.path.join(directory, c["files"]["probes"]), allow_pickle=False)
            Y = np.load(os.path.join(directory, c["files"]["reference"]), allow_pickle=False)
            if row_digests(Y) != c["row_digests"] or array_digest(Y) != c["out_digest"]:
                raise StateCorruptionError(f"reference outputs of {c['name']} do not match their digests")
            fn = None
            if c["fn_ref"]:
                try:
                    fn = resolve_ref(c["fn_ref"])
                except Exception:
                    fn = None
            extras = {}
            for k, r in c["extra_deps"].items():
                try:
                    extras[k] = (resolve_ref(r) if r else None, r)
                except Exception:
                    extras[k] = (None, r)
            tol = Tolerance(**c["tolerance"]) if c["tolerance"] else None
            ver.computations[c["name"]] = ProtectedComputation(
                name=c["name"], fn=fn, fn_ref=c["fn_ref"], probes=X, reference=Y, row_digests=c["row_digests"],
                out_digest=c["out_digest"], deps=c["deps"], batch_size=c["batch_size"], tolerance=tol,
                param_keys=c["param_keys"], extra_deps=extras, code_files_extra=c["code_files_extra"],
                domain=c["domain"], created=c["created"])
        return ver

    # -- fresh-process verification (DIRECTIVE §16 steps 2-5) ----------------------------------------------------
    def verify_fresh_process(self, state_path: str, factory: Union[str, Callable], *,
                             env: Optional[Mapping[str, str]] = None, extra_pythonpath: Sequence[str] = (),
                             bundle_dir: Optional[str] = None, timeout: float = 900.0,
                             python: Optional[str] = None, imports: Optional[Sequence[str]] = None
                             ) -> RetentionReport:
        """Save this registry, spawn a NEW interpreter that loads `state_path` (checksummed, see save_state),
        rebuilds the model with `factory(state_dict)` ('module:qualname' or an importable function), re-evaluates
        every protected computation and returns its report. `env` overrides environment variables of the child
        (e.g. thread counts) — such changes show up as 'env' dependency changes. `imports`: modules the child
        imports first (default: torch if this process has imported it, so both environments are comparable)."""
        fref = factory if isinstance(factory, str) else callable_ref(factory)
        if not fref:
            raise ValueError("factory must be importable ('module:qualname') to run in a fresh process")
        missing = [pc.name for pc in self.computations.values() if not pc.fn_ref]
        if missing:
            raise ValueError(f"computations with non-importable fn cannot be verified in a fresh process: {missing}")
        own = bundle_dir is None
        bdir = bundle_dir or tempfile.mkdtemp(prefix="clr-retention-")
        try:
            self.save(bdir)
            out = os.path.join(bdir, f"report-{uuid.uuid4().hex[:8]}.json")
            penv = dict(os.environ)
            penv.update(env or {})
            pp = [SRC_ROOT, *extra_pythonpath, penv.get("PYTHONPATH", "")]
            penv["PYTHONPATH"] = os.pathsep.join(p for p in pp if p)
            cmd = [python or sys.executable, "-m", "clr.verify", "check", "--bundle", bdir, "--state",
                   os.path.abspath(state_path), "--factory", fref, "--out", out]
            for m in (imports if imports is not None else [m for m in ("torch",) if m in sys.modules]):
                cmd += ["--import", m]
            r = subprocess.run(cmd, env=penv, capture_output=True, text=True, timeout=timeout)
            if not os.path.exists(out):
                raise RuntimeError(f"fresh-process verification failed (exit {r.returncode}):\n{r.stderr[-4000:]}")
            with open(out) as f:
                return RetentionReport.from_json(json.load(f))
        finally:
            if own:
                for fn in os.listdir(bdir):
                    os.remove(os.path.join(bdir, fn))
                os.rmdir(bdir)


# =====================================================================================================================
# Update gate: verify after every update, optionally reject (roll back) destructive updates
# =====================================================================================================================
class GuardedLearner:
    """Wraps a Learner. After every `observe` all protected computations are verified in-process.

    policy="record"   : keep the update, log the report.
    policy="raise"    : raise RetentionError on the first failing update (state is left updated).
    policy="rollback" : restore the pre-update state (bit-exact, from a deep copy) and count the rejection.
                        This is the transactional commit of DIRECTIVE §8 step 6-7 for *verified probes*; it is not a
                        guarantee for non-probe inputs unless the closure premises also hold (see report.closure_ok).
    Every other attribute (predict, end_task, state_dict, resources ...) is forwarded to the wrapped learner.
    """

    def __init__(self, learner: Any, verifier: RetentionVerifier, policy: str = "rollback", every: int = 1):
        if policy not in ("record", "raise", "rollback"):
            raise ValueError(policy)
        self.learner, self.verifier, self.policy, self.every = learner, verifier, policy, every
        self.n_updates = self.n_rejected = 0
        self.log: list[dict] = []

    def __getattr__(self, k: str) -> Any:
        if k in ("learner", "__deepcopy__", "__getstate__", "__setstate__"):
            raise AttributeError(k)
        return getattr(self.learner, k)

    def observe(self, x: Any, y: Any, task_id: Optional[int] = None) -> bool:
        """Returns True if the update was committed."""
        snap = snapshot_state(self.learner.state_dict()) if self.policy == "rollback" else None
        self.learner.observe(x, y, task_id=task_id)
        self.n_updates += 1
        if self.n_updates % self.every:
            return True
        rep = self.verifier.verify(self.learner, mode="post-update")
        self.log.append({"update": self.n_updates, "outputs_ok": rep.outputs_ok, "closure_ok": rep.closure_ok,
                         "failed": [c.name for c in rep.checks if c.status == "FAIL"]})
        if rep.outputs_ok:
            return True
        if self.policy == "raise":
            raise RetentionError(rep)
        if self.policy == "rollback":
            self.learner.load_state_dict(snap)
            self.n_rejected += 1
            self.log[-1]["rolled_back"] = True
            return False
        return True


# =====================================================================================================================
# Parameter diff (DIRECTIVE §16 step 9)
# =====================================================================================================================
@dataclasses.dataclass
class TensorDiff:
    key: str
    status: str             # same | changed | added | removed | shape | dtype
    shape: Optional[list] = None
    dtype: Optional[str] = None
    numel: int = 0
    n_changed: int = 0      # elements whose bits differ
    max_abs: float = 0.0
    l2: float = 0.0
    rel_l2: float = 0.0     # ||b - a|| / ||a||
    max_ulp: int = 0
    note: str = ""


@dataclasses.dataclass
class ParamDiff:
    entries: list[TensorDiff]

    @property
    def changed(self) -> list[TensorDiff]:
        return [e for e in self.entries if e.status != "same"]

    @property
    def identical(self) -> bool:
        return not self.changed

    def numel(self) -> tuple[int, int]:
        """(total elements in b, elements that differ from a)."""
        return (sum(e.numel for e in self.entries if e.status != "removed"),
                sum(e.n_changed for e in self.entries))

    def table(self, show_same: bool = False, max_rows: int = 60) -> str:
        rows = [e for e in self.entries if show_same or e.status != "same"][:max_rows]
        out = ["| key | status | shape | dtype | numel | changed | max_abs | rel_l2 | max_ulp |",
               "|---|---|---|---|---|---|---|---|---|"]
        for e in rows:
            out.append(f"| {e.key} | {e.status} | {e.shape} | {e.dtype} | {e.numel} | {e.n_changed} | "
                       f"{e.max_abs:.3g} | {e.rel_l2:.3g} | {e.max_ulp} |")
        tot, ch = self.numel()
        out.append(f"\n{len(self.changed)} of {len(self.entries)} leaves differ; {ch} of {tot} elements changed.")
        return "\n".join(out)

    def to_json(self) -> dict:
        return {"entries": [dataclasses.asdict(e) for e in self.entries], "n_changed_leaves": len(self.changed)}


def _leaf_info(v: Any) -> tuple[Optional[np.ndarray], str, Optional[list], bytes]:
    if _is_tensor(v):
        return as_numpy(v), str(v.dtype), list(v.shape), _tensor_bytes(v)
    if isinstance(v, (np.ndarray, np.generic)):
        a = np.ascontiguousarray(np.asarray(v))
        return a, a.dtype.str, list(a.shape), a.tobytes()
    return None, type(v).__name__, None, _leaf_digest(v).encode()


def _as_state(x: Any) -> Any:
    if isinstance(x, str):
        return load_state(x)
    if not isinstance(x, Mapping) and callable(getattr(x, "state_dict", None)):
        return x.state_dict()
    return x


def param_diff(a: Any, b: Any) -> ParamDiff:
    """Which leaves (tensors / scalars) differ between two states (dicts, saved state paths or objects with
    state_dict()), and by how much: number of elements whose bits changed, max |Δ|, ||Δ||, ||Δ||/||a||, max ulp."""
    fa, fb = flatten_tree(_as_state(a)), flatten_tree(_as_state(b))
    entries = []
    for k in sorted(set(fa) | set(fb)):
        if k not in fa or k not in fb:
            arr, dt, sh, _ = _leaf_info(fb[k] if k in fb else fa[k])
            m = int(arr.size) if arr is not None else 1
            entries.append(TensorDiff(k, "added" if k not in fa else "removed", sh, dt, m, m))
            continue
        xa, dta, sha, ba = _leaf_info(fa[k])
        xb, dtb, shb, bb = _leaf_info(fb[k])
        if xa is None or xb is None:
            same = ba == bb and dta == dtb
            entries.append(TensorDiff(k, "same" if same else "changed", None, dtb, 1, 0 if same else 1,
                                      note="" if same else f"{fa[k]!r} -> {fb[k]!r}"[:120]))
            continue
        if dta != dtb:
            entries.append(TensorDiff(k, "dtype", shb, f"{dta}->{dtb}", int(xb.size), int(xb.size)))
            continue
        if sha != shb:
            entries.append(TensorDiff(k, "shape", shb, dtb, int(xb.size), int(xb.size), note=f"{sha}->{shb}"))
            continue
        if ba == bb:
            entries.append(TensorDiff(k, "same", shb, dtb, int(xb.size)))
            continue
        isz = xa.dtype.itemsize
        if isz in (1, 2, 4, 8) and xa.dtype.kind != "c":
            u = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}[isz]
            nch = int((xa.view(u) != xb.view(u)).sum())
        else:
            nch = int((xa != xb).sum())
        e = TensorDiff(k, "changed", shb, dtb, int(xb.size), nch)
        if xa.dtype.kind in "fiub":
            d = xb.astype(np.float64) - xa.astype(np.float64)
            fin = d[np.isfinite(d)]
            e.max_abs = float(np.abs(fin).max()) if fin.size else float("inf")
            e.l2 = float(np.sqrt((fin ** 2).sum()))
            na = float(np.sqrt((xa.astype(np.float64) ** 2).sum()))
            e.rel_l2 = e.l2 / na if na > 0 else float("inf")
            if xa.dtype.kind == "f":
                e.max_ulp = int(ulp_distance(xa, xb).max())
        entries.append(e)
    return ParamDiff(entries)


# =====================================================================================================================
# CLI (used by verify_fresh_process)
# =====================================================================================================================
def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m clr.verify")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="verify a saved bundle against a saved state in this (fresh) process")
    c.add_argument("--bundle", required=True)
    c.add_argument("--state", required=True)
    c.add_argument("--factory", required=True, help="module:qualname of factory(state_dict) -> model")
    c.add_argument("--out", required=True)
    c.add_argument("--import", dest="imports", action="append", default=[],
                   help="modules to import before verification (e.g. torch, so its env is fingerprinted)")
    d = sub.add_parser("diff", help="parameter diff of two saved states")
    d.add_argument("a")
    d.add_argument("b")
    d.add_argument("--all", action="store_true")
    sub.add_parser("env", help="print the numerical-environment fingerprint")
    args = ap.parse_args(argv)
    if args.cmd == "env":
        print(json.dumps(numerical_env(), indent=1))
        return 0
    if args.cmd == "diff":
        print(param_diff(args.a, args.b).table(show_same=args.all))
        return 0
    for m in args.imports:
        importlib.import_module(m)
    sd = load_state(args.state)
    model = resolve_ref(args.factory)(sd)
    ver = RetentionVerifier.load(args.bundle)
    rep = ver.verify(model, mode="fresh-process")
    with open(args.out + ".tmp", "w") as f:
        json.dump(rep.to_json(), f)
    os.replace(args.out + ".tmp", args.out)
    return 0 if rep.outputs_ok else 1


if __name__ == "__main__":
    sys.exit(main())
