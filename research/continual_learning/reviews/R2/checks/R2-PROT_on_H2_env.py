"""R2-PROT on H2 (PSM): does a change of the declared numerical environment (OC2) fail closed or drift silently?

PSM's read path is BLAS-free and FMA-free; its only non-correctly-rounded operation is np.exp in the softmax weights.
numpy dispatches np.exp to different SIMD kernels per CPU feature level (RET-G DETERMINISM.md: 4.6% of np.exp values
differ by 1 ulp without AVX-512). A model saved on an AVX-512 host and loaded on an AVX2-only host (emulated here with
NPY_DISABLE_CPU_FEATURES) is the "cross-CPU dispatch" case H2 lists as untested (OC2).

For softmax and uniform read weights we save state + probes, then load in FRESH processes under:
  base       same environment
  no_avx512  NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_ICL AVX512_SPR"   (numpy dispatch X86_V3 = AVX2/FMA3 host)
  threads2   OMP/OPENBLAS/MKL threads = 2 (pinned to the same single CPU)
and report changed probe bits, whether PSM's load or locked_digest notices, and what the existing lab checker
(clr.verify.RetentionVerifier, fresh-process mode) reports for the same change.

Run (from research root):
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  PYTHONPATH=src taskset -c 49 /workspace/venvs/clr/bin/python reviews/R2/checks/R2-PROT_on_H2_env.py
Output: reviews/R2/checks/R2-PROT_on_H2_env.json (+ .out)
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True
import json  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
H2 = os.path.join(ROOT, "proposals", "H2", "proto")
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, H2)
sys.path.insert(0, SRC)
from slotmem import SlotMemLearner  # noqa: E402
from tracker import Tracked  # noqa: E402
from clr import streams as S  # noqa: E402
from clr.verify import RetentionVerifier, call_predict, save_state  # noqa: E402

SCR = os.environ.get("R2PROT_SCRATCH", tempfile.mkdtemp(prefix="r2prot_h2env_"))
os.makedirs(SCR, exist_ok=True)
OUT = os.path.join(HERE, "R2-PROT_on_H2_env.json")

ENVS = {
    "base": {},
    "no_avx512": {"NPY_DISABLE_CPU_FEATURES": "X86_V4 AVX512_ICL AVX512_SPR"},
    "threads2": {"OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"},
}

CHILD = r"""
import sys; sys.dont_write_bytecode=True
import json, numpy as np
sys.path.insert(0, %(h2)r); sys.path.insert(0, %(src)r)
from slotmem import SlotMemLearner
from tracker import bits
from clr.verify import numerical_env
L = SlotMemLearner.load(%(state)r)
P = np.load(%(probes)r); X, Y = P['X'], P['Y']
Pr = L.predict(X)
same = (bits(Pr) == bits(Y)).all(1)
d = np.abs(Pr - Y); u = np.abs(Pr.view(np.int64) - Y.view(np.int64))
e = numerical_env(threadpools=False)
print(json.dumps({'loaded': True, 'n': int(len(X)), 'n_changed': int((~same).sum()), 'max_abs_diff': float(d.max()),
                  'max_ulp': int(u.max()), 'digest': L.locked_digest(), 'numpy_dispatch': e.get('numpy_dispatch')}))
"""

FACTORY = '''
import json, sys
from slotmem import SlotMemLearner
def make(sd):
    cfg = json.loads(str(sd["cfg"]))
    m = SlotMemLearner(**cfg)
    m.load_state_dict(sd)
    return m
'''


def main():
    t0 = time.time()
    res = {"numpy": np.__version__}
    with open(os.path.join(SCR, "r2prot_psm_factory.py"), "w") as f:
        f.write(FACTORY)
    for weights in ("softmax", "uniform"):
        st = S.random_facts(n_tasks=80, facts_per_task=10, in_dim=64, seed=0)
        L = SlotMemLearner(64, 1, n_sub=64, heads=2, k=4, lam=1e-10, mode="bitwise", refit_sweeps=1, grow=True,
                           rho_seal=0.5, seed=0, weights=weights)
        tr = Tracked(L)
        for t in st.tasks:
            tr.observe(t.x_train, t.y_train)
            tr.end_task()
        X, Y, _ = tr.probes()
        # add unregistered "test" queries too (same distribution), to see how many outputs move at all
        Xq = np.random.default_rng(7).standard_normal((2000, 64))
        Yq = L.predict(Xq)
        Xall, Yall = np.vstack([X, Xq]), np.vstack([Y, Yq])
        state = os.path.join(SCR, f"psm_{weights}.npz")
        probes = os.path.join(SCR, f"probes_{weights}.npz")
        L.save(state)
        np.savez(probes, X=Xall, Y=Yall)
        r = {"n_probes_protected": int(len(X)), "n_queries_extra": int(len(Xq)), "n_banks": len(L.banks),
             "digest_parent": L.locked_digest()}
        for name, ev in ENVS.items():
            env = dict(os.environ); env.update(ev); env["PYTHONDONTWRITEBYTECODE"] = "1"
            code = CHILD % {"h2": H2, "src": SRC, "state": state, "probes": probes}
            p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=900, env=env)
            if p.returncode != 0:
                r[name] = {"loaded": False, "err": p.stderr[-400:]}
            else:
                o = json.loads(p.stdout.strip().splitlines()[-1])
                o["digest_equal_parent"] = o.pop("digest") == r["digest_parent"]
                # split: protected probes vs extra queries
                r[name] = o
            print(weights, name, r[name], flush=True)
        # per-split counts in the no_avx512 child (recompute with split)
        code = (CHILD.replace("print(json.dumps(", "n0=%d\nprint(json.dumps({'protected_changed': int((~same[:n0]).sum()),"
                              " 'queries_changed': int((~same[n0:]).sum())}));print(json.dumps(" % len(X)))
        code = code % {"h2": H2, "src": SRC, "state": state, "probes": probes}
        env = dict(os.environ); env.update(ENVS["no_avx512"]); env["PYTHONDONTWRITEBYTECODE"] = "1"
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=900, env=env)
        r["no_avx512_split"] = json.loads(p.stdout.strip().splitlines()[-2]) if p.returncode == 0 else p.stderr[-300:]
        print(weights, "split", r["no_avx512_split"], flush=True)

        # the lab's existing checker on the same change (fresh process, environment fingerprint)
        ver = RetentionVerifier()
        ver.register(f"psm_{weights}/protected_probes", L, X, fn=call_predict,
                     domain="registered PSM probes (bitwise)")
        sp = os.path.join(SCR, f"psm_{weights}_verify.npz")
        save_state(L.state_dict(), sp)
        vv = {}
        for name in ("base", "no_avx512"):
            try:
                rep = ver.verify_fresh_process(sp, "r2prot_psm_factory:make", env=ENVS[name],
                                               extra_pythonpath=[SCR, H2])
                c = rep.checks[0]
                vv[name] = {"status": c.status, "verdict": c.verdict, "n_bitwise_equal": c.n_bitwise_equal,
                            "n": c.n_probes, "max_ulp": c.max_ulp,
                            "dep_changes": {k: v for k, v in c.dep_changes.items() if v}}
            except Exception as e:  # pragma: no cover
                vv[name] = {"error": repr(e)[:400]}
            print(weights, "clr.verify", name, vv[name], flush=True)
        r["clr_verify_fresh_process"] = vv
        res[weights] = r
    res["wall_s"] = time.time() - t0
    with open(OUT + ".tmp", "w") as f:
        json.dump(res, f, indent=1)
    os.replace(OUT + ".tmp", OUT)
    for fn in os.listdir(SCR):
        p = os.path.join(SCR, fn)
        if os.path.isfile(p):
            os.remove(p)


if __name__ == "__main__":
    main()
