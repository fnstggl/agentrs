#!/usr/bin/env python
"""REPRO-1 INDEPENDENT implementation of Protected Slot Memory (PSM) integrity (DIRECTIVE Part 5 §33 item 3).

Written from the specification in proposals/H2/PROPOSAL.md §1-2 (architecture, U1-U3, OC1-OC5, Theorem 1); it does not
import proposals/H2/proto and does not copy its code. Components:
  * bank = frozen random query map (H heads) + two frozen unit sub-key codebooks per head (product keys, N = n^2 slots),
    exact product-key top-k with stable (index) tie-breaking, softmax or uniform weights;
  * row-local read program: every product / sum is an elementwise IEEE op accumulated in a fixed order (no BLAS, no
    threads), so a row's bits cannot depend on the rest of the batch;
  * U1 bitwise write: minimum-norm ridge correction on unlocked footprint slots of the newest bank only;
  * U2 consolidate: protect only VERIFIED facts (|err| < tol): lock footprint, store 64-bit footprint signature;
  * U3 grow: seal the newest bank when its locked fraction exceeds rho_seal, append a bank with a fresh frozen map;
  * gates g_b = g_{b-1} AND NOT (sig_{b-1}(x) in sealed signature set of bank b-1), applied with np.where.
Re-evaluation protocol (own): after every task, every protected probe is re-read and compared bit-for-bit with the bits
recorded at protection time, rotating three batch compositions (all probes in one batch; shuffled and mixed 1:1 with
fresh random inputs; chunks of 7). Counter-checks: BLAS GEMM query (batch dependence), null-space (projection) writes,
a 1e-3 query-map perturbation (trainable address map), 1-ulp tamper of a locked value vs a state digest, and a
save -> fresh process -> reload -> continue-learning persistence check.

Usage: PYTHONPATH=src taskset -c 99 python reviews/repro/code/REPRO-1/h2/indep_psm.py {stream,checks} --seeds ...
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

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "out", "h2_indep")


def lin_rowlocal(X, M):
    """X (b, d) times M^T (M: r x d) with a fixed sequential elementwise accumulation (row-local, no BLAS)."""
    acc = X[:, 0:1] * M[None, :, 0]
    for i in range(1, X.shape[1]):
        acc = acc + X[:, i:i + 1] * M[None, :, i]
    return acc


def seqsum(A):
    """Sum over the last axis in a fixed order (elementwise adds)."""
    s = A[..., 0].copy()
    for i in range(1, A.shape[-1]):
        s = s + A[..., i]
    return s


class Bank:
    def __init__(self, seed, d_in, d_out, n=64, H=2, k=4, dq=16, weights="softmax", tau=0.05):
        rng = np.random.default_rng([seed, 2024])
        self.n, self.H, self.k, self.dq, self.weights, self.tau = n, H, k, dq, weights, tau
        self.Q = rng.standard_normal((H, dq, d_in)) / np.sqrt(d_in)
        K = rng.standard_normal((H, 2, n, dq // 2))
        self.K = K / np.sqrt(seqsum(K * K))[..., None]
        self.V = np.zeros((n * n, d_out))
        self.locked = np.zeros(n * n, bool)
        self.sigs: set[bytes] = set()
        self.sealed = False
        self.map_hash = hashlib.sha256(self.Q.tobytes() + self.K.tobytes()).hexdigest()
        self.seed = seed

    def address(self, X, blas=False):
        b = len(X)
        slots = np.zeros((b, self.H, self.k), np.int64)
        w = np.zeros((b, self.H, self.k))
        for h in range(self.H):
            q = X @ self.Q[h].T if blas else lin_rowlocal(X, self.Q[h])
            halves = []
            for c in range(2):
                qc = q[:, c * self.dq // 2:(c + 1) * self.dq // 2]
                qc = qc / np.sqrt(seqsum(qc * qc))[:, None]
                halves.append(lin_rowlocal(qc, self.K[h, c]))
            s1, s2 = halves
            i1 = np.argsort(-s1, axis=1, kind="stable")[:, :self.k]
            i2 = np.argsort(-s2, axis=1, kind="stable")[:, :self.k]
            cand = np.take_along_axis(s1, i1, 1)[:, :, None] + np.take_along_axis(s2, i2, 1)[:, None, :]
            cand = cand.reshape(b, -1)
            best = np.argsort(-cand, axis=1, kind="stable")[:, :self.k]
            a, c2 = best // self.k, best % self.k
            slots[:, h] = np.take_along_axis(i1, a, 1) * self.n + np.take_along_axis(i2, c2, 1)
            sc = np.take_along_axis(cand, best, 1)
            if self.weights == "uniform":
                w[:, h] = 1.0 / self.k
            else:
                e = np.exp((sc - sc[:, 0:1]) / self.tau)
                w[:, h] = e / seqsum(e)[:, None]
        return slots, w

    def read(self, slots, w):
        y = np.zeros((len(slots), self.V.shape[1]))
        for h in range(self.H):
            for j in range(self.k):
                y = y + w[:, h, j:j + 1] * self.V[slots[:, h, j]]
        return y

    @staticmethod
    def signature(slots):
        s = np.sort(slots.reshape(len(slots), -1), axis=1)
        return [hashlib.blake2b(r.tobytes(), digest_size=8).digest() for r in s]


class PSM:
    def __init__(self, seed, d_in, d_out, mode="bitwise", rho_seal=0.5, lam=1e-9, tol=1e-6, **bank_kw):
        self.seed, self.d_in, self.d_out, self.mode, self.rho_seal, self.lam, self.tol = seed, d_in, d_out, mode, rho_seal, lam, tol
        self.bank_kw = bank_kw
        self.banks = [Bank(seed * 1000 + 0, d_in, d_out, **bank_kw)]
        self.blocked = 0
        self.prot_rows: list[tuple] = []     # (bank index, slots, w) of protected probes in their bank (nullspace mode)

    def forward(self, X, blas=False, return_addr=False):
        y = np.zeros((len(X), self.d_out))
        gate = np.ones(len(X), bool)
        addr = []
        for bi, B in enumerate(self.banks):
            sl, w = B.address(X, blas)
            addr.append((sl, w))
            yb = B.read(sl, w)
            y = np.where(gate[:, None], y + yb, y)
            if bi < len(self.banks) - 1:
                sig = Bank.signature(sl)
                closes = np.array([s in B.sigs for s in sig]) if B.sealed else np.zeros(len(X), bool)
                gate = gate & ~closes
        return (y, gate, addr) if return_addr else y

    def write(self, X, Y):
        y, gate, addr = self.forward(X, return_addr=True)
        B = self.banks[-1]
        sl, w = addr[-1]
        rows = np.where(gate)[0]
        if len(rows) == 0:
            return
        R = (Y - y)[rows]
        cols = np.unique(sl[rows].ravel())
        if self.mode == "bitwise":
            cols = cols[~B.locked[cols]]
        if len(cols) == 0:
            self.blocked += len(rows)
            return
        pos = {c: i for i, c in enumerate(cols)}
        A = np.zeros((len(rows), len(cols)))
        for r_i, r in enumerate(rows):
            for h in range(B.H):
                for j in range(B.k):
                    c = sl[r, h, j]
                    if c in pos:
                        A[r_i, pos[c]] += w[r, h, j]
        if self.mode == "nullspace":
            # protected probes of this bank touching the columns: sum_s w_{p,s} dV[s] = 0
            C = []
            for (bi, psl, pw) in self.prot_rows:
                if bi != len(self.banks) - 1:
                    continue
                row = np.zeros(len(cols)); hit = False
                for h in range(B.H):
                    for j in range(B.k):
                        c = psl[h, j]
                        if c in pos:
                            row[pos[c]] += pw[h, j]; hit = True
                if hit:
                    C.append(row)
            if C:
                C = np.array(C)
                _, s, Vt = np.linalg.svd(C, full_matrices=True)
                r = int(np.sum(s > 1e-12 * s[0]))
                N = Vt[r:].T
                if N.shape[1] == 0:
                    self.blocked += len(rows)
                    return
                AN = A @ N
                dV = N @ (AN.T @ np.linalg.solve(AN @ AN.T + self.lam * np.eye(len(rows)), R))
            else:
                dV = A.T @ np.linalg.solve(A @ A.T + self.lam * np.eye(len(rows)), R)
        else:
            dV = A.T @ np.linalg.solve(A @ A.T + self.lam * np.eye(len(rows)), R)
            self.blocked += int(np.sum(np.all(A == 0, axis=1)))
        if self.mode == "bitwise":
            assert not B.locked[cols].any()
        B.V[cols] += dV

    def consolidate(self, X, Y):
        """Protect verified rows whose newest-bank gate is open; returns (protected X, reference bits)."""
        y, gate, addr = self.forward(X, return_addr=True)
        ok = gate & (np.max(np.abs(y - Y), axis=1) < self.tol)
        B = self.banks[-1]
        sl, w = addr[-1]
        if self.mode in ("bitwise", "nullspace"):
            for r in np.where(ok)[0]:
                B.locked[sl[r].ravel()] = True
                self.prot_rows.append((len(self.banks) - 1, sl[r].copy(), w[r].copy()))
            for s, o in zip(Bank.signature(sl), ok):
                if o:
                    B.sigs.add(s)
        if B.locked.mean() > self.rho_seal:
            B.sealed = True
            self.banks.append(Bank(self.seed * 1000 + len(self.banks), self.d_in, self.d_out, **self.bank_kw))
        return X[ok], y[ok].copy()

    def digest(self):
        h = hashlib.sha256()
        for B in self.banks:
            h.update(B.map_hash.encode()); h.update(B.locked.tobytes()); h.update(B.V[B.locked].tobytes())
            h.update(b"".join(sorted(B.sigs))); h.update(bytes([B.sealed]))
        return h.hexdigest()

    def save(self, path):
        d = {"meta": json.dumps({"seed": self.seed, "d_in": self.d_in, "d_out": self.d_out, "mode": self.mode,
                                 "rho_seal": self.rho_seal, "bank_kw": self.bank_kw, "n_banks": len(self.banks),
                                 "map_hashes": [B.map_hash for B in self.banks],
                                 "bank_seeds": [B.seed for B in self.banks]})}
        for i, B in enumerate(self.banks):
            d[f"V{i}"] = B.V; d[f"L{i}"] = B.locked; d[f"S{i}"] = np.frombuffer(b"".join(sorted(B.sigs)) or b"", np.uint8)
            d[f"sealed{i}"] = np.array(B.sealed)
        np.savez(path, **d)

    @classmethod
    def load(cls, path):
        z = np.load(path)
        m = json.loads(str(z["meta"]))
        P = cls(m["seed"], m["d_in"], m["d_out"], m["mode"], m["rho_seal"], **m["bank_kw"])
        P.banks = []
        for i in range(m["n_banks"]):
            B = Bank(m["bank_seeds"][i], m["d_in"], m["d_out"], **m["bank_kw"])
            if B.map_hash != m["map_hashes"][i]:
                raise ValueError("address map hash mismatch")
            B.V = z[f"V{i}"].copy(); B.locked = z[f"L{i}"].copy(); B.sealed = bool(z[f"sealed{i}"])
            raw = z[f"S{i}"].tobytes()
            B.sigs = {raw[j:j + 8] for j in range(0, len(raw), 8)}
            P.banks.append(B)
        return P


def bits(a):
    return np.ascontiguousarray(a).view(np.uint64)


def recheck(P, probes, refs, rng, how):
    if len(probes) == 0:
        return 0, 0
    if how == 0:
        out = P.forward(probes)
    elif how == 1:
        perm = rng.permutation(len(probes))
        fresh = rng.standard_normal((len(probes), probes.shape[1]))
        Xm = np.vstack([probes[perm], fresh])
        mix = rng.permutation(len(Xm))
        ym = P.forward(Xm[mix])
        inv = np.empty_like(mix); inv[mix] = np.arange(len(mix))
        out = np.empty_like(refs); out[perm] = ym[inv[:len(probes)]]
    else:
        out = np.vstack([P.forward(probes[i:i + 7]) for i in range(0, len(probes), 7)])
    ok = np.all(bits(out) == bits(refs), axis=1)
    return len(probes), int(ok.sum())


def run_stream(seed, T=400, m=10, d_in=16, d_out=2, mode="bitwise", weights="softmax", n=64, check_every=1):
    rng = np.random.default_rng([seed, 55])
    P = PSM(seed, d_in, d_out, mode=mode, n=n, weights=weights)
    probes = np.zeros((0, d_in)); refs = np.zeros((0, d_out))
    n_eval = n_ok = 0
    facts_X, facts_Y = [], []
    t0 = time.time()
    for t in range(T):
        X = rng.standard_normal((m, d_in)); Y = rng.standard_normal((m, d_out))
        facts_X.append(X); facts_Y.append(Y)
        P.write(X, Y)
        px, py = P.consolidate(X, Y)
        probes = np.vstack([probes, px]); refs = np.vstack([refs, py])
        if (t + 1) % check_every == 0:
            a, b = recheck(P, probes, refs, rng, t % 3)
            n_eval += a; n_ok += b
    Xall, Yall = np.vstack(facts_X), np.vstack(facts_Y)
    recall = float(np.mean(np.max(np.abs(P.forward(Xall) - Yall), axis=1) < 0.1))
    last = slice(int(0.9 * len(Xall)), None)
    recall_last = float(np.mean(np.max(np.abs(P.forward(Xall[last]) - Yall[last]), axis=1) < 0.1))
    return P, probes, refs, {"seed": seed, "mode": mode, "weights": weights, "T": T, "m": m, "n_facts": T * m,
                             "protected": int(len(probes)), "banks": len(P.banks), "rechecks": n_eval,
                             "bit_failures": n_eval - n_ok, "recall@0.1": recall, "recall_last10pct@0.1": recall_last,
                             "blocked_rows": P.blocked, "wall_s": time.time() - t0}


def exp_stream(seeds):
    rows = []
    for seed in seeds:
        for weights in ("softmax", "uniform"):
            P, probes, refs, r = run_stream(seed, weights=weights)
            # persistence: save -> fresh process -> reload -> compare bits -> continue 50 tasks -> compare again
            os.makedirs(OUT, exist_ok=True)
            sp = os.path.join(OUT, f"state_s{seed}_{weights}.npz"); pp = os.path.join(OUT, f"probes_s{seed}_{weights}.npz")
            P.save(sp); np.savez(pp, X=probes, R=refs)
            cmd = [sys.executable, os.path.abspath(__file__), "verify", sp, pp, "--seeds", str(seed)]
            pr = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
            r["fresh_process"] = json.loads(pr.stdout.strip().splitlines()[-1]) if pr.returncode == 0 else pr.stderr[-500:]
            r["digest_before_save"] = P.digest()
            for f in (sp, pp):
                os.remove(f)
            rows.append(r)
            print(json.dumps(r), flush=True)
    return rows


def verify_main(sp, pp, seed):
    P = PSM.load(sp)
    z = np.load(pp)
    X, R = z["X"], z["R"]
    rng = np.random.default_rng([seed, 77])
    out = {"digest_fresh": P.digest()}
    a, b = recheck(P, X, R, rng, 0)
    out["reload_identical"] = f"{b}/{a}"
    n_eval = n_ok = 0
    for t in range(50):                                  # continue learning in the fresh process
        Xn = rng.standard_normal((10, X.shape[1])); Yn = rng.standard_normal((10, R.shape[1]))
        P.write(Xn, Yn); P.consolidate(Xn, Yn)
        a, b = recheck(P, X, R, rng, t % 3)
        n_eval += a; n_ok += b
    out["continued_50_tasks_rechecks"] = n_eval
    out["continued_50_tasks_failures"] = n_eval - n_ok
    print(json.dumps(out))


def exp_checks(seeds):
    rows = []
    for seed in seeds:
        rng = np.random.default_rng([seed, 9])
        P, probes, refs, r = run_stream(seed, T=150)
        res = {"seed": seed, "base": r}
        # (C2) BLAS GEMM query: does a row's output depend on the batch composition?
        Xb = probes[:200]
        single = np.vstack([P.forward(Xb[i:i + 1], blas=True) for i in range(len(Xb))])
        batch = P.forward(Xb, blas=True)
        res["blas_rows_bits_differ_single_vs_batch"] = int(np.sum(~np.all(bits(single) == bits(batch), axis=1)))
        single_bi = np.vstack([P.forward(Xb[i:i + 1]) for i in range(len(Xb))])
        res["rowlocal_rows_bits_differ_single_vs_batch"] = int(np.sum(~np.all(bits(single_bi) == bits(P.forward(Xb)), axis=1)))
        res["blas_vs_recorded_bits_differ"] = int(np.sum(~np.all(bits(batch) == bits(refs[:200]), axis=1)))
        # (C1) trainable address map: perturb one bank's query map by 1e-3 (as a gradient step would)
        Q0 = P.banks[0].Q.copy()
        P.banks[0].Q = Q0 + 1e-3 * rng.standard_normal(Q0.shape)
        out = P.forward(probes)
        res["querymap_perturbed_probe_failures"] = f"{int(np.sum(~np.all(bits(out) == bits(refs), axis=1)))}/{len(probes)}"
        P.banks[0].Q = Q0
        # tamper: 1 ulp on one locked value -> probe check vs digest
        d0 = P.digest()
        det_probe = det_digest = 0
        for trial in range(20):
            B = P.banks[int(rng.integers(len(P.banks)))]
            li = np.where(B.locked)[0]
            if len(li) == 0:
                continue
            s = int(rng.choice(li)); c = int(rng.integers(B.V.shape[1]))
            old = B.V[s, c]
            B.V[s, c] = np.nextafter(old, np.inf)
            out = P.forward(probes)
            det_probe += int(np.any(~np.all(bits(out) == bits(refs), axis=1)))
            det_digest += int(P.digest() != d0)
            B.V[s, c] = old
        res["tamper_1ulp_detected_by_probes"] = f"{det_probe}/20"
        res["tamper_1ulp_detected_by_digest"] = f"{det_digest}/20"
        # (C4) null-space (projection) writes instead of write masks
        Pn, pn, rn, rr = run_stream(seed, T=150, mode="nullspace")
        res["nullspace"] = rr
        rows.append(res)
        print(json.dumps(res), flush=True)
    return rows


if __name__ == "__main__":
    sys.path.insert(0, os.path.join(HERE, *[".."] * 4, "src"))
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=["stream", "checks", "verify"])
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 1001])
    a = ap.parse_args()
    if a.exp == "verify":
        verify_main(a.paths[0], a.paths[1], a.seeds[0])
        sys.exit(0)
    from clr.verify import numerical_env
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    res = exp_stream(a.seeds) if a.exp == "stream" else exp_checks(a.seeds)
    payload = {"exp": a.exp, "seeds": a.seeds, "wall_s": time.time() - t0, "env": numerical_env(), "result": res}
    tmp = os.path.join(OUT, f"{a.exp}.json.tmp")
    json.dump(payload, open(tmp, "w"), indent=1, default=float)
    os.replace(tmp, os.path.join(OUT, f"{a.exp}.json"))
    print("DONE", time.time() - t0)
