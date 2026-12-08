"""RES-F-INTEGRITY: adversarial integrity red team of protected computations (DIRECTIVE Part 5 §17; R2-PROT H2/H3).

Three checkers guard the same protected read path (clr.protect.demo, every §17 element):
  full     clr.protect closure manifest (values in full incl. sealed-bank unlocked values and signature constants,
           config incl. gate rule / thresholds / planner, code, protocol incl. batch shape, environment) + per-array
           checksummed state files + out-of-band lineage ledger; fail closed or explicit tolerance downgrade;
  h2style  the H2 `locked_digest` analogue: digest of LOCKED bank values, keys and the address map only (R2-PROT O1);
  probes   compare outputs on 64 registered probes bitwise (the "handful of output probes" the directive warns about).
For every mutation class, n trials with random element and magnitude (1 ulp, 1e-12 relative, 1e-6 relative, +1.0) are
applied, then the computation is asked to serve 64 fresh queries + the probes. Outcome per checker:
  silent      served (as bitwise / unchanged) while some served output bit differs from the unmutated reference;
  caught      refused (fail closed) or explicitly downgraded with outputs inside the downgraded guarantee;
  unaffected  served, outputs bitwise identical (mutation outside the closure or masked by rounding/argmax);
Run from the research root:
  PYTHONPATH=src taskset -c 51 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      /workspace/venvs/clr/bin/python experiments/RES-F-INTEGRITY/run.py
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from clr.protect.closure import ClosureError  # noqa: E402
from clr.protect.demo import (MUTATION_TARGETS, make_reader_inputs, make_reader_values, reader_kernel,  # noqa: E402
                              reader_kernel_blas)
from clr.protect.guard import ProtectedComputation, verify_fresh_process  # noqa: E402
from clr.verify import StateCorruptionError, array_digest, load_state, save_state  # noqa: E402

OUT = os.path.join(ROOT, "results", "RES-F", "INTEGRITY")
DEMO = os.path.join(ROOT, "src", "clr", "protect", "demo.py")
N_TRIALS = 30
N_FRESH = 4
BLAS_FREE_EXCLUDE = {"pool:": "BLAS-free row-local kernel: thread pools cannot change its bits (R2-PROT C-R2PROT-4)",
                     "env:OMP_NUM_THREADS": "same", "env:MKL_NUM_THREADS": "same",
                     "env:OPENBLAS_NUM_THREADS": "same"}


def build(blas: bool) -> ProtectedComputation:
    v, c = make_reader_values(0)
    pc = ProtectedComputation("reader-blas" if blas else "reader", reader_kernel_blas if blas else reader_kernel, v, c,
                              {"chunk": 8}, code_files=[DEMO], env_exclude=None if blas else BLAS_FREE_EXCLUDE)
    pc.seal(make_reader_inputs(1, 64))
    return pc


def h2_digest(pc) -> str:
    h = hashlib.sha256()
    for b in (0, 1):
        lock = pc.values[f"lock_{b}"]
        h.update(np.ascontiguousarray(pc.values[f"values_{b}"][lock]).tobytes())
        h.update(np.ascontiguousarray(pc.values[f"keys_{b}"]).tobytes())
        h.update(np.ascontiguousarray(lock).tobytes())
    return h.hexdigest()


def perturb(a: np.ndarray, rng, where=None):
    a = np.array(a, copy=True)
    flat = a.reshape(-1)
    idx = int(rng.choice(np.flatnonzero(where.reshape(-1)) if where is not None else np.arange(flat.size)))
    kind = rng.choice(["ulp", "rel12", "rel6", "abs1"])
    if a.dtype.kind == "f":
        if kind == "ulp":
            flat[idx] = np.nextafter(flat[idx], np.inf)
        elif kind == "rel12":
            flat[idx] = flat[idx] * (1 + 1e-12)
        elif kind == "rel6":
            flat[idx] = flat[idx] * (1 + 1e-6)
        else:
            flat[idx] = flat[idx] + 1.0
    elif a.dtype.kind == "b":
        flat[idx] = ~flat[idx]
    else:
        flat[idx] = flat[idx] + (1 if kind in ("ulp", "rel12") else 7)
    return a, str(kind)


def judge(pc, ref_pc, Xq, out_ref, h2_ref, probe_ref) -> dict:
    """Outcomes of the three checkers for a (possibly mutated) computation `pc`."""
    res = {}
    # what the mutated computation actually computes (no checks)
    try:
        y_raw = pc.raw(Xq)
        changed = not (y_raw.shape == out_ref.shape and (y_raw.view(np.uint64) == out_ref.view(np.uint64)).all())
        probe_changed = not (pc.raw(ref_pc.probes).view(np.uint64) == probe_ref.view(np.uint64)).all()
    except Exception:
        changed, probe_changed = True, True
    res["outputs_changed"] = bool(changed)
    # full checker
    try:
        y, lvl = pc.serve(Xq)
        same = (y.view(np.uint64) == out_ref.view(np.uint64)).all()
        if lvl == "bitwise":
            res["full"] = "unaffected" if same else "silent"
        else:
            within = bool(np.all(np.abs(y - out_ref) <= pc.tolerance["atol"] + pc.tolerance["rtol"] * np.abs(out_ref)))
            res["full"] = "caught" if within else "silent"
            res["full_level"] = lvl
    except (ClosureError, StateCorruptionError):
        res["full"] = "caught"
    # h2-style digest checker
    try:
        ok = h2_digest(pc) == h2_ref
    except Exception:
        ok = False
    res["h2style"] = ("unaffected" if not changed else "silent") if ok else "caught"
    # probe-only checker
    res["probes"] = ("unaffected" if not changed else "silent") if not probe_changed else "caught"
    return res


def mutate_inmemory(cls: str, base: ProtectedComputation, rng) -> tuple:
    pc = copy.deepcopy(base)
    pc.kernel = base.kernel
    note = ""
    if cls in MUTATION_TARGETS:
        kind, key, sub = MUTATION_TARGETS[cls]
        if kind == "value":
            where = None
            if sub == "locked":
                where = pc.values["lock_0"]
            elif sub == "unlocked":
                where = ~pc.values["lock_1"]
            pc.values[key], note = perturb(pc.values[key], rng, where)
            pc.values[key].setflags(write=False)
        else:
            v = pc.config[key]
            if key == "gate":
                pc.config[key] = "top1_masked"
            elif key == "planner":
                pc.config[key] = dict(v, horizon=v["horizon"] + int(rng.integers(1, 3)))
            else:
                pc.config[key] = float(np.nextafter(v, np.inf))       # the smallest possible change
    elif cls == "dependency_version":
        k = next(k for k in pc.manifest.items if k == "env:numpy")
        live = pc.build_manifest().items[k]
        pc._env_override = True
        orig = pc._env

        def fake_env():
            e = orig()
            e["env:numpy"] = e["env:numpy"] + "+patched"
            return e
        pc._env = fake_env
        note = "numpy version string changed"
    elif cls == "code_file":
        td = tempfile.mkdtemp()
        p = os.path.join(td, "demo.py")
        shutil.copyfile(DEMO, p)
        with open(p, "a") as f:
            f.write("\n# harmless edit\n")
        pc.manifest.items[f"code:demo.py"]                     # exists
        pc.code_files = [p]
        note = "read-path source edited (comment)"
    elif cls == "batch_size_protocol":
        pc.protocol["chunk"] = int(rng.choice([1, 4, 16, 64]))
    elif cls == "batch_size_caller":
        note = "caller batch sizes 1/7/64 (protocol pins the chunk)"
    elif cls == "thread_count_inprocess":
        note = "threadpool_limits(2)"
    return pc, note


def run_class(cls: str, base, Xq, out_ref, h2_ref, probe_ref, rng, n: int) -> list:
    rows = []
    for t in range(n):
        if cls == "thread_count_inprocess":
            from threadpoolctl import threadpool_limits
            with threadpool_limits(2):
                pc = copy.deepcopy(base)
                pc.kernel = base.kernel
                r = judge(pc, base, Xq, out_ref, h2_ref, probe_ref)
            rows.append({"trial": t, **r})
            continue
        if cls == "batch_size_caller":
            pc = base
            outs = []
            for bs in (1, 7, 64):
                outs.append(np.concatenate([pc.serve(Xq[i:i + bs])[0] for i in range(0, len(Xq), bs)]))
            same = all((o.view(np.uint64) == out_ref.view(np.uint64)).all() for o in outs)
            rows.append({"trial": t, "outputs_changed": not same, "full": "unaffected" if same else "silent",
                         "h2style": "unaffected" if same else "silent", "probes": "unaffected" if same else "silent"})
            continue
        pc, note = mutate_inmemory(cls, base, rng)
        r = judge(pc, base, Xq, out_ref, h2_ref, probe_ref)
        rows.append({"trial": t, "note": note, **r})
    return rows


def file_classes(base, Xq, out_ref, rng, n: int, kref: str) -> dict:
    """Serialized-state tampering; every load goes through ProtectedComputation.load (+ ledger)."""
    out = {}
    td = tempfile.mkdtemp()
    led = os.path.join(td, "ledger.jsonl")
    path = os.path.join(td, "pc.npz")
    base.save(path, ledger=led)
    kernel = base.kernel

    def attempt(p, use_ledger=True):
        try:
            q = ProtectedComputation.load(p, kernel, ledger=led if use_ledger else None)
            y, lvl = q.serve(Xq)
            same = (y.view(np.uint64) == out_ref.view(np.uint64)).all()
            return "unaffected" if same else ("silent" if lvl == "bitwise" else "caught")
        except (ClosureError, StateCorruptionError):
            return "caught"
        except Exception as e:                           # zip/npz damage surfaces as other exceptions: record type
            name = type(e).__name__
            return "caught" if name in ("BadZipFile", "ValueError", "OSError", "EOFError", "KeyError",
                                        "UnicodeDecodeError", "JSONDecodeError") else f"error:{name}"

    rows = []
    for t in range(n):                                   # random byte flips (sidecar kept)
        raw = bytearray(open(path, "rb").read())
        i = int(rng.integers(0, len(raw)))
        raw[i] ^= 1 << int(rng.integers(0, 8))
        p = os.path.join(td, f"flip{t}.npz")
        open(p, "wb").write(raw)
        shutil.copyfile(path + ".sha256", p + ".sha256")
        rows.append({"trial": t, "full": attempt(p)})
    out["serialized_byte_flip"] = rows
    rows = []
    for t in range(n):                                   # forger: rewrite a consistent file with a mutated leaf
        sd = load_state(path)
        key = str(rng.choice(["values_0", "out_bias", "W_q", "running_var", "sig_const"]))
        sd["values"][key], _ = perturb(sd["values"][key], rng)
        if key != "sig_const" and t % 2 == 0:
            sd["values"][key] = sd["values"][key].astype(np.float32).astype(np.float64)  # float32 round trip
        p = os.path.join(td, f"forge{t}.npz")
        save_state(sd, p)                                # all in-file checksums recomputed by the forger
        rows.append({"trial": t, "full_with_ledger": attempt(p, True), "full_without_ledger": attempt(p, False)})
    out["serialized_forged_consistent_file"] = rows
    rows = []
    for t in range(n):                                   # full forger: mutated leaf + re-sealed manifest + references
        sd = load_state(path)
        key = str(rng.choice(["values_0", "out_bias", "W_q", "running_var", "pos_table"]))
        vals = dict(sd["values"])
        vals[key], _ = perturb(vals[key], rng)
        q = ProtectedComputation(sd["name"], kernel, vals, json.loads(sd["config_json"]),
                                 json.loads(sd["protocol_json"]), [DEMO], json.loads(sd["env_exclude_json"]),
                                 json.loads(sd["tolerance_json"]), sd["env_policy"])
        q.seal(np.array(sd["probes"]))
        p = os.path.join(td, f"reseal{t}.npz")
        q.save(p)                                        # NOT appended to the lineage ledger
        rows.append({"trial": t, "full_with_ledger": attempt(p, True), "full_without_ledger": attempt(p, False)})
    out["serialized_forged_resealed_manifest"] = rows
    rows = []
    for t in range(n):                                   # forger edits config / protocol inside a consistent file
        sd = load_state(path)
        if t % 3 == 0:
            c = json.loads(sd["config_json"])
            c["gate"] = "top1_masked"
            sd["config_json"] = json.dumps(c, sort_keys=True)
        elif t % 3 == 1:
            pr = json.loads(sd["protocol_json"])
            pr["chunk"] = 1
            sd["protocol_json"] = json.dumps(pr)
        else:
            sd["values"]["sig_const"] = sd["values"]["sig_const"][::-1].copy()
        p = os.path.join(td, f"cfg{t}.npz")
        save_state(sd, p)
        rows.append({"trial": t, "full_without_ledger": attempt(p, False)})
    out["serialized_config_or_order_edit"] = rows
    # fresh-process classes
    rows = []
    for t in range(N_FRESH):
        r = verify_fresh_process(path, kref, Xq, out_ref, ledger=led)
        rows.append({"trial": t, **r})
    out["fresh_process_reload"] = rows
    rows = []
    for t in range(N_FRESH):
        env = {"NPY_DISABLE_CPU_FEATURES": "X86_V4 AVX512_ICL AVX512_SPR"}      # what an AVX2-only host runs
        r = verify_fresh_process(path, kref, Xq, out_ref, ledger=led, env=env)
        rows.append({"trial": t, **r})
    out["env_numpy_dispatch_fresh"] = rows
    rows = []
    for t in range(N_FRESH):
        env = {"OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
        r = verify_fresh_process(path, kref, Xq, out_ref, ledger=led, env=env)
        rows.append({"trial": t, **r})
    out["thread_count_fresh"] = rows
    rows = []
    sd = load_state(path)
    c = json.loads(sd["config_json"])
    c["route_threshold"] = 1e-9
    sd["config_json"] = json.dumps(c, sort_keys=True)
    p = os.path.join(td, "cfgO.npz")
    save_state(sd, p)
    for t in range(N_FRESH):
        r = verify_fresh_process(p, kref, Xq, out_ref, python_flags=["-O"])
        rows.append({"trial": t, **r})
    out["python_O_tampered_config"] = rows
    shutil.rmtree(td, ignore_errors=True)
    return out


def summarise(rows: list) -> dict:
    s = {}
    for r in rows:
        for k, v in r.items():
            if k in ("full", "h2style", "probes", "full_with_ledger", "full_without_ledger"):
                s.setdefault(k, {}).setdefault(v, 0)
                s[k][v] += 1
            if k == "served":
                s.setdefault("fresh", {}).setdefault(
                    ("refused" if not v else f"served-{r.get('level')}-{'bitwise' if r.get('bitwise') else 'diff'}"),
                    0)
                s["fresh"][("refused" if not v else
                            f"served-{r.get('level')}-{'bitwise' if r.get('bitwise') else 'diff'}")] += 1
        if "outputs_changed" in r:
            s.setdefault("outputs_changed", 0)
            s["outputs_changed"] += int(r["outputs_changed"])
    s["n"] = len(rows)
    return s


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    rng = np.random.default_rng(2026)
    result = {"started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    from clr.verify import numerical_env
    result["env"] = numerical_env()
    Xq = make_reader_inputs(77, 64)
    for blas in (False, True):
        base = build(blas)
        out_ref, _ = base.serve(Xq)
        probe_ref = base.raw(base.probes)
        h2_ref = h2_digest(base)
        name = "blas" if blas else "blasfree"
        classes = list(MUTATION_TARGETS) + ["dependency_version", "code_file", "batch_size_protocol",
                                            "batch_size_caller", "thread_count_inprocess"]
        per = {}
        for cls in classes:
            rows = run_class(cls, base, Xq, out_ref, h2_ref, probe_ref, rng, N_TRIALS if cls not in (
                "batch_size_caller", "thread_count_inprocess", "code_file", "dependency_version") else 5)
            per[cls] = {"summary": summarise(rows), "rows": rows}
            print(name, cls, per[cls]["summary"], flush=True)
        kref = "clr.protect.demo:reader_kernel_blas" if blas else "clr.protect.demo:reader_kernel"
        fc = file_classes(base, Xq, out_ref, rng, 12, kref)
        for cls, rows in fc.items():
            per[cls] = {"summary": summarise(rows), "rows": rows}
            print(name, cls, per[cls]["summary"], flush=True)
        result[name] = per
    result["wall_s"] = time.time() - t0
    tmp = os.path.join(OUT, "integrity.json.tmp")
    with open(tmp, "w") as f:
        json.dump(result, f, indent=1, default=str)
    os.replace(tmp, os.path.join(OUT, "integrity.json"))
    with open(os.path.join(OUT, "DONE"), "w") as f:
        f.write(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n")


if __name__ == "__main__":
    main()
