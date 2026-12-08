"""RET-G determinism measurement (DIRECTIVE §16/§17; theory/RETENTION_GUARANTEES.md §4).

Question: on this machine, which floating-point computations are bit-reproducible
  (a) within a process (repeat), (b) across processes, (c) across thread counts 1 vs 2,
  (d) across library kernel paths (OpenBLAS core type, MKL CNR branch, ATen ISA level, numpy SIMD dispatch),
  (e) across a library-wide FTZ/DAZ flag set by another library in the same process,
  (f) across save/load (in-process and fresh process), batch composition, alignment, accumulation order and dtype?

Driver:  python determinism_probe.py driver --work <scratch dir> --out results/retention/determinism.json
Worker:  python determinism_probe.py worker --cfg <name> --work <dir> [--ref <dir>]
Every worker is a fresh interpreter; thread counts and kernel-path variables are set in its environment before
numpy/torch are imported. The first config (T1_a) writes reference outputs; every other worker compares the full
output arrays against them (bitwise digest, #elements differing, max |diff|, max ulp).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))          # research/continual_learning
SRC = os.path.join(ROOT, "src")

CONFIGS = {
    # name: (threads, extra env, flush_denormal)
    "T1_a": (1, {}, False),
    "T1_b": (1, {}, False),
    "T2_a": (2, {}, False),
    "T2_b": (2, {}, False),
    "T2_openblas_Haswell": (2, {"OPENBLAS_CORETYPE": "Haswell"}, False),
    "T2_mkl_cbwr_AVX2": (2, {"MKL_CBWR": "AVX2"}, False),
    "T2_mkl_cbwr_COMPATIBLE": (2, {"MKL_CBWR": "COMPATIBLE"}, False),
    "T2_aten_avx2": (2, {"ATEN_CPU_CAPABILITY": "avx2"}, False),
    "T2_npy_no_avx512": (2, {"NPY_DISABLE_CPU_FEATURES": "X86_V4 AVX512_ICL AVX512_SPR"}, False),
    "T2_torch_flush_denormal": (2, {}, True),
}


# =====================================================================================================================
# worker
# =====================================================================================================================
def worker(cfg: str, work: str, ref: str | None) -> dict:
    threads, _, ftz = CONFIGS[cfg]
    import numpy as np
    import torch
    from scipy import linalg as sla
    sys.path.insert(0, SRC)
    from clr.analytic import AnalyticLearner, FeatureMap, ridge_joint
    from clr import streams
    from clr.verify import (analytic_learner_from_state, array_digest, load_state, numerical_env, save_state,
                            tree_digest, ulp_distance)

    torch.set_num_threads(threads)
    if ftz:
        torch.set_flush_denormal(True)
    rng = np.random.default_rng(12345)
    g = torch.Generator().manual_seed(12345)

    outputs: dict[str, np.ndarray] = {}
    stats: dict[str, dict] = {}
    t0 = time.time()

    def rec(name, fn, reps=3):
        outs = [np.ascontiguousarray(np.asarray(fn())) for _ in range(reps)]
        ds = [array_digest(o) for o in outs]
        outputs[name] = outs[0]
        stats[name] = {"digest": ds[0], "within_process_repeat_identical": len(set(ds)) == 1,
                       "shape": list(outs[0].shape), "dtype": outs[0].dtype.str}

    def th(x):
        return x.detach().numpy()

    # ---- inputs (PCG64 / torch CPU generator: deterministic; their digests are recorded) ----------------------------
    A64 = rng.standard_normal((1024, 1024))
    B64 = rng.standard_normal((1024, 1024))
    A32, B32 = A64.astype(np.float32), B64.astype(np.float32)
    v64 = rng.standard_normal(10_000_000)
    w64 = rng.standard_normal(10_000_000)
    v32 = v64.astype(np.float32)
    X = rng.standard_normal((256, 512))
    W = rng.standard_normal((512, 256)) / np.sqrt(512)
    M = rng.standard_normal((512, 512))
    SPD = M @ M.T / 512 + np.eye(512)
    RHS = rng.standard_normal((512, 4))
    E = rng.standard_normal((256, 1024))
    stats["_inputs"] = {"digest": hashlib.sha256(b"".join(array_digest(a).encode() for a in
                                                          (A64, B64, v64, w64, X, W, M, E))).hexdigest()}

    # ---- numpy / OpenBLAS -----------------------------------------------------------------------------------------
    rec("np_gemm_f64_1024", lambda: A64 @ B64)
    rec("np_gemm_f32_1024", lambda: A32 @ B32)
    rec("np_gemm_f64_256x512x256", lambda: X @ W)
    rec("np_gemv_f64_1024", lambda: A64 @ v64[:1024])
    rec("np_dot_f64_1e7", lambda: np.array([np.dot(v64, w64)]))
    rec("np_sum_f32_1e7", lambda: np.array([v32.sum()]))
    rec("np_exp_f64", lambda: np.exp(E))
    rec("np_cos_f64", lambda: np.cos(E * 3.0))
    rec("np_tanh_f32", lambda: np.tanh(E.astype(np.float32)))
    rec("scipy_cho_solve_512", lambda: sla.cho_solve(sla.cho_factor(SPD, lower=True), RHS))
    rec("np_linalg_solve_512", lambda: np.linalg.solve(SPD, RHS))
    rec("np_subnormal_mul", lambda: np.array([2.5e-310, 1e-315, 3e-320]) * np.array([0.5, 0.25, 1.0]))

    # batch composition: row i of a batched product vs the same row computed alone (gemm with m=1, and gemv)
    full = X @ W
    rows_m1 = np.vstack([X[i:i + 1] @ W for i in range(len(X))])
    rows_v = np.vstack([X[i] @ W for i in range(len(X))])
    half = np.vstack([X[:128] @ W, X[128:] @ W])
    X32, W32 = X.astype(np.float32), W.astype(np.float32)
    full32 = X32 @ W32
    rows32 = np.vstack([X32[i:i + 1] @ W32 for i in range(len(X))])
    # alignment: same values, base address offset by 8 bytes (not 64-byte aligned)
    buf = np.empty(X.size + 1)
    Xmis = buf[1:].reshape(X.shape)
    Xmis[...] = X
    stats["np_batch_invariance"] = {
        "rows_equal_batched_vs_single_gemm_f64": int((full == rows_m1).all(1).sum()),
        "rows_equal_batched_vs_gemv_f64": int((full == rows_v).all(1).sum()),
        "rows_equal_batch256_vs_2x128_f64": int((full == half).all(1).sum()),
        "rows_equal_batched_vs_single_f32": int((full32 == rows32).all(1).sum()),
        "n_rows": len(X),
        "max_ulp_batched_vs_single_f64": int(ulp_distance(full, rows_m1).max()),
        "misaligned_input_bitwise_equal": bool(array_digest(Xmis @ W) == array_digest(full)),
        "misaligned_address_mod_64": int(Xmis.ctypes.data % 64)}

    # ---- torch (MKL / oneDNN / ATen) ------------------------------------------------------------------------------
    tA64, tB64 = torch.from_numpy(A64), torch.from_numpy(B64)
    tA32, tB32 = torch.from_numpy(A32), torch.from_numpy(B32)
    tv32 = torch.from_numpy(v32)
    torch.manual_seed(0)
    lin = torch.nn.Linear(512, 512)
    mlp = torch.nn.Sequential(torch.nn.Linear(512, 1024), torch.nn.ReLU(), torch.nn.Linear(1024, 1024),
                              torch.nn.GELU(), torch.nn.Linear(1024, 64))
    tX = torch.from_numpy(X.astype(np.float32))
    tE = torch.from_numpy(E.astype(np.float32))
    with torch.no_grad():
        rec("th_mm_f32_1024", lambda: th(tA32 @ tB32))
        rec("th_mm_f64_1024", lambda: th(tA64 @ tB64))
        rec("th_linear_f32_256x512", lambda: th(lin(tX)))
        rec("th_mlp_f32_256", lambda: th(mlp(tX)))
        rec("th_sum_f32_1e7", lambda: th(tv32.sum()).reshape(1))
        rec("th_dot_f32_1e7", lambda: th(torch.dot(tv32, tv32)).reshape(1))
        rec("th_softmax_f32", lambda: th(torch.softmax(tE, dim=1)))
        rec("th_exp_f32", lambda: th(torch.exp(tE)))
        rec("th_gelu_f32", lambda: th(torch.nn.functional.gelu(tE)))
        rec("th_subnormal_mul_f64", lambda: th(torch.tensor([2.5e-310, 1e-315, 3e-320], dtype=torch.float64)
                                               * torch.tensor([0.5, 0.25, 1.0], dtype=torch.float64)))
        tfull = lin(tX)
        trows = torch.cat([lin(tX[i:i + 1]) for i in range(len(tX))])
        mfull = mlp(tX)
        mrows = torch.cat([mlp(tX[i:i + 1]) for i in range(len(tX))])
        stats["th_batch_invariance"] = {
            "rows_equal_linear_batched_vs_single": int((tfull == trows).all(1).sum()),
            "rows_equal_mlp_batched_vs_single": int((mfull == mrows).all(1).sum()),
            "n_rows": len(tX),
            "max_ulp_mlp_batched_vs_single": int(ulp_distance(th(mfull), th(mrows)).max())}
        stats["cross_library"] = {
            "torch_vs_numpy_gemm_f64_bitwise": bool(array_digest(th(tA64 @ tB64)) == array_digest(A64 @ B64)),
            "torch_vs_numpy_gemm_f64_max_ulp": int(ulp_distance(th(tA64 @ tB64), A64 @ B64).max()),
            "torch_vs_numpy_gemm_f32_bitwise": bool(array_digest(th(tA32 @ tB32)) == array_digest(A32 @ B32)),
            "torch_vs_numpy_gemm_f32_max_ulp": int(ulp_distance(th(tA32 @ tB32), A32 @ B32).max()),
            "scipy_cho_solve_vs_numpy_solve_max_ulp": int(ulp_distance(
                sla.cho_solve(sla.cho_factor(SPD, lower=True), RHS), np.linalg.solve(SPD, RHS)).max()),
        }

    # ---- AnalyticLearner ------------------------------------------------------------------------------------------
    s = streams.linear_subspaces(n_tasks=10, in_dim=16, out_dim=2, seed=3)
    probes = np.vstack([t.x_test for t in s.tasks])

    def train(order=None, batch=None, dtype_note=""):
        L = AnalyticLearner(FeatureMap("rff", 16, 256, seed=7), 2, lam=1.0)
        for i in (order if order is not None else range(len(s.tasks))):
            t = s.tasks[i]
            if batch is None:
                L.observe(t.x_train, t.y_train)
            else:
                for j in range(0, len(t.x_train), batch):
                    L.observe(t.x_train[j:j + batch], t.y_train[j:j + batch])
        return L

    L = train()
    stats["an_train_state"] = {"digest": tree_digest(L.state_dict())}
    rec("an_train_then_predict", lambda: L.predict(probes))
    saved = os.path.join(work, "analytic_reference_state.npz")
    if ref is None:
        save_state(L.state_dict(), saved)          # the state every other config evaluates (trained under T1_a)
    Lr = analytic_learner_from_state(load_state(saved))
    rec("an_eval_saved_state", lambda: Lr.predict(probes))
    # same model, but the readout W is materialised once (under T1_a) and frozen: eval = fmap(x) @ W (no solve)
    wpath = os.path.join(work, "analytic_reference_W.npy")
    if ref is None:
        np.save(wpath, Lr.stats.W)
    Wm = np.load(wpath)
    rec("an_eval_materialized_W", lambda: Lr.fmap(probes) @ Wm)
    rec("an_eval_materialized_W_rowwise", lambda: np.vstack([Lr.fmap(probes[i:i + 1]) @ Wm
                                                             for i in range(len(probes))]))
    # in-process save/load round trip
    p_before = L.predict(probes)
    tmp = os.path.join(work, f"tmp_{cfg}.npz")
    save_state(L.state_dict(), tmp)
    L2 = analytic_learner_from_state(load_state(tmp))
    os.remove(tmp)
    os.remove(tmp + ".sha256")
    Lp = train(order=list(range(9, -1, -1)))
    Lb = train(batch=1)
    Z = np.vstack([t.x_train for t in s.tasks])
    Yall = np.vstack([t.y_train for t in s.tasks])
    Wj = ridge_joint(L.fmap(Z), Yall, 1.0)
    pj = L.fmap(probes) @ Wj
    p32 = (L.fmap(probes).astype(np.float32) @ L.stats.W.astype(np.float32)).astype(np.float64)
    scale = float(np.abs(p_before).max())
    stats["analytic_numerics"] = {
        "saveload_in_process_bitwise": bool(array_digest(L2.predict(probes)) == array_digest(p_before)),
        "reversed_task_order_bitwise": bool(array_digest(Lp.predict(probes)) == array_digest(p_before)),
        "reversed_task_order_max_abs": float(np.abs(Lp.predict(probes) - p_before).max()),
        "reversed_task_order_max_ulp": int(ulp_distance(Lp.predict(probes), p_before).max()),
        "batch1_vs_task_batches_bitwise": bool(array_digest(Lb.predict(probes)) == array_digest(p_before)),
        "batch1_vs_task_batches_max_abs": float(np.abs(Lb.predict(probes) - p_before).max()),
        "incremental_vs_joint_qr_max_abs": float(np.abs(pj - p_before).max()),
        "float32_eval_vs_float64_max_abs": float(np.abs(p32 - p_before).max()),
        "float32_eval_vs_float64_max_rel": float(np.abs(p32 - p_before).max() / scale),
        "prediction_scale_max_abs": scale,
        "cond_A": float(L.stats.cond())}

    # ---- compare to / write reference -----------------------------------------------------------------------------
    os.makedirs(os.path.join(work, "ref"), exist_ok=True)
    for name, out in outputs.items():
        path = os.path.join(work, "ref", name + ".npy")
        if ref is None:
            np.save(path, out)
        else:
            R = np.load(path)
            same = array_digest(R) == stats[name]["digest"]
            st = stats[name]
            st["bitwise_equal_to_T1_a"] = same
            if not same and R.shape == out.shape and R.dtype == out.dtype:
                st["n_elements_differing"] = int((R.view(np.uint8).reshape(R.size, -1)
                                                  != out.view(np.uint8).reshape(out.size, -1)).any(1).sum())
                st["n_elements"] = int(R.size)
                st["max_abs_vs_T1_a"] = float(np.abs(R.astype(np.float64) - out.astype(np.float64)).max())
                st["max_ulp_vs_T1_a"] = int(ulp_distance(R, out).max())
    try:
        from numpy._core._multiarray_umath import __cpu_features__ as cf
        stats["numpy_cpu_dispatch"] = {k: bool(cf.get(k)) for k in ("X86_V3", "X86_V4", "AVX512_SKX",
                                                                    "AVX512_ICL", "AVX512_SPR")}
    except Exception as e:  # pragma: no cover
        stats["numpy_cpu_dispatch"] = {"error": repr(e)}
    env = numerical_env()
    return {"cfg": cfg, "threads": threads, "flush_denormal": ftz, "pid": os.getpid(), "env": env,
            "wall_s": time.time() - t0, "stats": stats}


# =====================================================================================================================
# driver
# =====================================================================================================================
def run_cfg(cfg: str, work: str, first: bool) -> dict:
    threads, extra, _ = CONFIGS[cfg]
    env = dict(os.environ)
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[k] = str(threads)
    for k in ("OPENBLAS_CORETYPE", "MKL_CBWR", "ATEN_CPU_CAPABILITY", "NPY_DISABLE_CPU_FEATURES"):
        env.pop(k, None)
    env.update(extra)
    env["PYTHONPATH"] = SRC
    out = os.path.join(work, f"{cfg}.json")
    cmd = [sys.executable, os.path.abspath(__file__), "worker", "--cfg", cfg, "--work", work, "--json", out]
    if not first:
        cmd += ["--ref", work]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{cfg} failed:\n{r.stderr[-3000:]}")
    with open(out) as f:
        return json.load(f)


def fresh_process_verifier_check(work: str) -> dict:
    """Retention verifier on the analytic reference state: in-process registration, fresh-process verification
    under T1, T2 and OPENBLAS_CORETYPE=Haswell."""
    sys.path.insert(0, SRC)
    import numpy as np
    from clr import streams
    from clr.verify import RetentionVerifier, analytic_learner_from_state, dep_feature_map, load_state
    s = streams.linear_subspaces(n_tasks=10, in_dim=16, out_dim=2, seed=3)
    probes = np.vstack([t.x_test for t in s.tasks])
    st = os.path.join(work, "analytic_reference_state.npz")
    L = analytic_learner_from_state(load_state(st))
    ver = RetentionVerifier()
    ver.register("analytic/all_tasks", L, probes, extra_deps={"fmap": dep_feature_map},
                 domain="test inputs of all 10 tasks of S1b linear_subspaces(seed=3)")
    res = {"registration_env_threads": os.environ.get("OPENBLAS_NUM_THREADS")}
    for name, env in (("T1", {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}),
                      ("T2", {"OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"}),
                      ("T2_Haswell", {"OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2",
                                      "OPENBLAS_CORETYPE": "Haswell"})):
        rep = ver.verify_fresh_process(st, analytic_learner_from_state, env=env, imports=[])
        c = rep.checks[0]
        res[name] = {"verdict": c.verdict, "status": c.status, "bitwise": f"{c.n_bitwise_equal}/{c.n_probes}",
                     "max_abs": c.max_abs, "max_ulp": c.max_ulp, "changed_deps": c.dep_changes}
    return res


def driver(work: str, out: str) -> None:
    os.makedirs(work, exist_ok=True)
    t0 = time.time()
    runs = {}
    for i, cfg in enumerate(CONFIGS):
        runs[cfg] = run_cfg(cfg, work, first=(i == 0))
        print(f"{cfg}: {runs[cfg]['wall_s']:.1f}s", flush=True)
    # one more: the fresh-process verifier itself, registered in a 1-thread process
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONPATH=SRC)
    r = subprocess.run([sys.executable, os.path.abspath(__file__), "verifier", "--work", work], env=env,
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-3000:])
    with open(os.path.join(work, "verifier.json")) as f:
        ver = json.load(f)
    import numpy, scipy, torch, platform
    meta = {"date_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "python": sys.version.split()[0],
            "numpy": numpy.__version__, "scipy": scipy.__version__, "torch": torch.__version__,
            "platform": platform.platform(), "cpu_affinity": sorted(os.sched_getaffinity(0)),
            "command": " ".join(sys.argv), "wall_s": time.time() - t0}
    with open(out, "w") as f:
        json.dump({"meta": meta, "configs": {k: {"threads": v[0], "env": v[1], "flush_denormal": v[2]}
                                             for k, v in CONFIGS.items()},
                   "runs": runs, "fresh_process_verifier": ver}, f, indent=1)
    print(f"wrote {out} in {time.time() - t0:.1f}s")


def tables(path: str) -> str:
    """Markdown tables from determinism.json (used to build DETERMINISM.md)."""
    with open(path) as f:
        d = json.load(f)
    runs = d["runs"]
    cfgs = list(runs)
    ref = runs[cfgs[0]]["stats"]
    names = [k for k, v in ref.items() if isinstance(v, dict) and "within_process_repeat_identical" in v]
    out = ["| computation | " + " | ".join(c for c in cfgs[1:]) + " |", "|---|" + "---|" * (len(cfgs) - 1)]
    for n in names:
        cells = []
        for c in cfgs[1:]:
            st = runs[c]["stats"][n]
            if st.get("bitwise_equal_to_T1_a"):
                cell = "="
            else:
                cell = (f"{st.get('n_elements_differing')}/{st.get('n_elements')} el, "
                        f"{st.get('max_abs_vs_T1_a', float('nan')):.1e} abs, {st.get('max_ulp_vs_T1_a')} ulp")
            if not st["within_process_repeat_identical"]:
                cell += " (repeat differs!)"
            cells.append(cell)
        out.append(f"| {n} | " + " | ".join(cells) + " |")
    ts = [runs[c]["stats"]["an_train_state"]["digest"][:10] for c in cfgs]
    out.append("| an_train_state (S,B digest) | " + " | ".join(
        "=" if t == ts[0] else f"differs ({t})" for t in ts[1:]) + " |")
    rep_ok = all(runs[c]["stats"][n]["within_process_repeat_identical"] for c in cfgs for n in names)
    out.append(f"\nWithin-process repeat (3x) bit-identical for every computation in every config: {rep_ok}. "
               f"Inputs identical across configs: {len({runs[c]['stats']['_inputs']['digest'] for c in cfgs}) == 1}.")
    out.append("\n| config | " + " | ".join(["np batch vs single-row (f64)", "np batch vs gemv", "np 256 vs 2x128",
                                               "np f32 batch vs single", "torch Linear batch vs single",
                                               "torch MLP batch vs single", "misaligned input =", "numpy dispatch"])
               + " |")
    out.append("|---|" + "---|" * 8)
    for c in cfgs:
        a, b = runs[c]["stats"]["np_batch_invariance"], runs[c]["stats"]["th_batch_invariance"]
        nd = runs[c]["stats"].get("numpy_cpu_dispatch", {})
        out.append(f"| {c} | {a['rows_equal_batched_vs_single_gemm_f64']}/{a['n_rows']} | "
                   f"{a['rows_equal_batched_vs_gemv_f64']}/{a['n_rows']} | {a['rows_equal_batch256_vs_2x128_f64']}/"
                   f"{a['n_rows']} | {a['rows_equal_batched_vs_single_f32']}/{a['n_rows']} | "
                   f"{b['rows_equal_linear_batched_vs_single']}/{b['n_rows']} | "
                   f"{b['rows_equal_mlp_batched_vs_single']}/{b['n_rows']} | {a['misaligned_input_bitwise_equal']} | "
                   f"X86_V4={nd.get('X86_V4')} |")
    out.append("\n| config | " + " | ".join(runs[cfgs[0]]["stats"]["analytic_numerics"]) + " |")
    out.append("|---|" + "---|" * len(runs[cfgs[0]]["stats"]["analytic_numerics"]))
    for c in cfgs:
        v = runs[c]["stats"]["analytic_numerics"]
        out.append(f"| {c} | " + " | ".join(f"{x:.3g}" if isinstance(x, float) else str(x) for x in v.values())
                   + " |")
    out.append("\n| config | " + " | ".join(runs[cfgs[0]]["stats"]["cross_library"]) + " |")
    out.append("|---|" + "---|" * len(runs[cfgs[0]]["stats"]["cross_library"]))
    for c in cfgs:
        v = runs[c]["stats"]["cross_library"]
        out.append(f"| {c} | " + " | ".join(str(x) for x in v.values()) + " |")
    out.append("\nFresh-process verifier (registered in a 1-thread process, AnalyticLearner, 1280 probes):\n")
    out.append("| child process | verdict | bitwise | max_abs | max_ulp | changed dependencies |")
    out.append("|---|---|---|---|---|---|")
    for k, v in d["fresh_process_verifier"].items():
        if isinstance(v, dict):
            ch = "; ".join(f"{a}: " + ", ".join(x for x in b if not x.startswith("pool:"))
                           for a, b in v["changed_deps"].items()) or "none"
            out.append(f"| {k} | {v['verdict']} | {v['bitwise']} | {v['max_abs']:.2g} | {v['max_ulp']} | {ch} |")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("table")
    t.add_argument("json")
    w = sub.add_parser("worker")
    w.add_argument("--cfg", required=True)
    w.add_argument("--work", required=True)
    w.add_argument("--ref")
    w.add_argument("--json", required=True)
    d = sub.add_parser("driver")
    d.add_argument("--work", required=True)
    d.add_argument("--out", required=True)
    v = sub.add_parser("verifier")
    v.add_argument("--work", required=True)
    a = ap.parse_args()
    if a.cmd == "table":
        print(tables(a.json))
    elif a.cmd == "worker":
        res = worker(a.cfg, a.work, a.ref)
        with open(a.json, "w") as f:
            json.dump(res, f)
    elif a.cmd == "verifier":
        res = fresh_process_verifier_check(a.work)
        with open(os.path.join(a.work, "verifier.json"), "w") as f:
            json.dump(res, f)
    else:
        driver(a.work, a.out)


if __name__ == "__main__":
    main()
