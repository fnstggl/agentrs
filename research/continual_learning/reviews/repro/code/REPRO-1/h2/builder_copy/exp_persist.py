"""E4 — persistence: train -> save -> FRESH PROCESS -> bit-identical predictions on all protected probes; then keep
learning in that process, save again, verify the original probes in a THIRD process. Also negative controls:
(a) a tampered locked value must be detected by the probe check; (b) a changed address-map config must be refused.

usage: python exp_persist.py --seed 0                    (orchestrates everything, spawns the verifier processes)
       python exp_persist.py --verify STATE.npz PROBES.npz   (internal: verifier process)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np

_HERE = "/workspace/agentrs-wt-clr/research/continual_learning/proposals/H2/proto"  # REPRO-1: builder proto dir (imports)
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..", "..", "..", "src")))
from slotmem import SlotMemLearner  # noqa: E402
from tracker import Tracked, bits  # noqa: E402
from clr.core import BOUNDARIES, RunConfig, run_stream  # noqa: E402
from clr import streams as S  # noqa: E402

RES = os.environ["REPRO_OUT"]  # REPRO-1: redirected output
SCR = os.environ.get("H2_SCRATCH", os.path.join(_HERE, "results", "persist_tmp"))


def sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a, np.float64).tobytes()).hexdigest()


def verify(state: str, probes: str, continue_tasks: int = 0, seed: int = 0, save_to: str = "") -> dict:
    L = SlotMemLearner.load(state)
    digest0 = L.locked_digest()
    P = np.load(probes)
    X, Y = P["X"], P["Y"]
    out = {}
    for name, chunks in [("one_batch", [len(X)]), ("singletons_first500", [1] * min(500, len(X))),
                         ("chunks_7", [7] * (len(X) // 7 + 1))]:
        preds, s = [], 0
        for c in chunks:
            if s >= len(X):
                break
            preds.append(L.predict(X[s:s + c]))
            s += c
        Pr = np.vstack(preds)
        n = len(Pr)
        out[name] = {"n": n, "bit_identical": int((bits(Pr) == bits(Y[:n])).all(1).sum()),
                     "sha_match": sha(Pr) == sha(Y[:n])}
    if continue_tasks:
        st = S.random_facts(n_tasks=continue_tasks, facts_per_task=10, in_dim=L.in_dim, seed=1000 + seed)
        for t in st.tasks:
            L.observe(t.x_train, t.y_train)
            L.end_task()
        Pr = L.predict(X)
        out["after_continue"] = {"tasks": continue_tasks, "bit_identical": int((bits(Pr) == bits(Y)).all(1).sum()),
                                 "n": len(X), "n_banks": len(L.banks), "protected_total": L.stats["protected"]}
        if save_to:
            L.save(save_to)
    out["locked_digest_at_load"] = digest0
    out["pid"] = os.getpid()
    return out


def orchestrate(seed: int) -> dict:
    os.makedirs(SCR, exist_ok=True)
    res = {"seed": seed}
    for sname in ["facts", "ci"]:
        if sname == "facts":
            st = S.random_facts(n_tasks=300, facts_per_task=10, in_dim=64, seed=seed)
            L = SlotMemLearner(64, 1, n_sub=64, heads=2, k=4, lam=1e-10, mode="bitwise", refit_sweeps=1, grow=True,
                               rho_seal=0.5, seed=seed)
        else:
            st = S.gaussian_class_incremental(n_tasks=30, classes_per_task=2, in_dim=32, seed=seed)
            L = SlotMemLearner(32, st.out_dim, classification=True, n_sub=64, heads=4, k=8, lam=1e-2,
                               mode="bitwise", refit_sweeps=2, grow=True, rho_seal=0.5, seed=seed)
        tr = Tracked(L)
        run_stream(tr, st, BOUNDARIES, RunConfig(eval_every=len(st.tasks), curve_points=1, seed=seed))
        X, Y, _ = tr.probes()
        state = os.path.join(SCR, f"{sname}_s{seed}_state.npz")
        probes = os.path.join(SCR, f"{sname}_s{seed}_probes.npz")
        L.save(state)
        np.savez(probes, X=X, Y=Y)
        dig = L.locked_digest()
        r = {"n_probes": int(len(X)), "n_banks": len(L.banks), "state_bytes_on_disk": os.path.getsize(state),
             "parent_pid": os.getpid(), "locked_digest_parent": dig}
        # fresh process #1: load + verify + continue learning + save
        state2 = os.path.join(SCR, f"{sname}_s{seed}_state2.npz")
        cmd = [sys.executable, os.path.abspath(__file__), "--verify", state, probes, "--seed", str(seed)]
        if sname == "facts":
            cmd += ["--continue_tasks", "200", "--save_to", state2]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        r["process1"] = json.loads(p.stdout.strip().splitlines()[-1]) if p.returncode == 0 else {"err": p.stderr[-2000:]}
        if sname == "facts" and p.returncode == 0:
            p2 = subprocess.run([sys.executable, os.path.abspath(__file__), "--verify", state2, probes, "--seed",
                                 str(seed)], capture_output=True, text=True, timeout=3600)
            r["process2_after_continued_learning"] = json.loads(p2.stdout.strip().splitlines()[-1]) \
                if p2.returncode == 0 else {"err": p2.stderr[-2000:]}
        # negative control (a): tamper one locked value
        sd = dict(np.load(state))
        locked = np.unpackbits(sd["b0_locked"])[: 64 * 64].astype(bool)
        j = int(np.where(locked)[0][0])
        sd["b0_V"] = sd["b0_V"].copy()
        sd["b0_V"][j, 0] = np.nextafter(sd["b0_V"][j, 0], np.inf)   # 1-ulp change
        tam = os.path.join(SCR, f"{sname}_s{seed}_tampered.npz")
        np.savez(tam, **sd)
        p3 = subprocess.run([sys.executable, os.path.abspath(__file__), "--verify", tam, probes], capture_output=True,
                            text=True, timeout=3600)
        r["tampered_1ulp"] = json.loads(p3.stdout.strip().splitlines()[-1]) if p3.returncode == 0 else \
            {"err": p3.stderr[-500:]}
        r["tamper_detected_by_digest"] = r["tampered_1ulp"].get("locked_digest_at_load") != dig
        r["digest_match_process1"] = r["process1"].get("locked_digest_at_load") == dig
        # negative control (b): different address-map seed in cfg -> must refuse
        sd2 = dict(np.load(state))
        cfg = json.loads(str(sd2["cfg"]))
        cfg["seed"] = cfg["seed"] + 1
        sd2["cfg"] = json.dumps(cfg)
        bad = os.path.join(SCR, f"{sname}_s{seed}_badcfg.npz")
        np.savez(bad, **sd2)
        p4 = subprocess.run([sys.executable, os.path.abspath(__file__), "--verify", bad, probes], capture_output=True,
                            text=True, timeout=3600)
        r["wrong_address_map_refused"] = (p4.returncode != 0) and ("content hash" in p4.stderr)
        res[sname] = r
        print(sname, json.dumps(r), flush=True)
    for f in os.listdir(SCR):
        if f"_s{seed}_" in f:
            os.remove(os.path.join(SCR, f))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--verify", nargs=2, default=None)
    ap.add_argument("--continue_tasks", type=int, default=0)
    ap.add_argument("--save_to", default="")
    a = ap.parse_args()
    if a.verify:
        print(json.dumps(verify(a.verify[0], a.verify[1], a.continue_tasks, a.seed, a.save_to)))
    else:
        t0 = time.time()
        res = orchestrate(a.seed)
        res["wall_s"] = time.time() - t0
        os.makedirs(RES, exist_ok=True)
        with open(os.path.join(RES, f"persist_s{a.seed}.json"), "w") as f:
            json.dump(res, f, indent=1)
