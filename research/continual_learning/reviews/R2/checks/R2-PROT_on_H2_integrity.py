"""R2-PROT on H2 (PSM): adversarial integrity tests on the dependency closure of protected reads (DIRECTIVE §17).

For each attack we report: how many protected probes change bits, whether PSM's own integrity mechanisms notice
(locked_digest(), address-map content hash on load, cfg assertion on load), i.e. FAIL-CLOSED vs SILENT DRIFT.
Also runs "supporting" checks that try to break Theorem 1 with *authorized* operations only (U1-U3) and with batch
composition / thread-independent read paths; those are reported honestly even when they support the target.

Run (from research root):
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  PYTHONPATH=src taskset -c 49 /workspace/venvs/clr/bin/python reviews/R2/checks/R2-PROT_on_H2_integrity.py
Output: reviews/R2/checks/R2-PROT_on_H2_integrity.json (+ .out = stdout)
Imports proposals/H2/proto/slotmem.py read-only (no bytecode written).
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True
import copy  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
H2 = os.path.join(ROOT, "proposals", "H2", "proto")
sys.path.insert(0, H2)
sys.path.insert(0, os.path.join(ROOT, "src"))
import slotmem  # noqa: E402
from slotmem import SlotMemLearner, footprint_sig  # noqa: E402
from tracker import Tracked, bits  # noqa: E402
from clr import streams as S  # noqa: E402

SCR = os.environ.get("R2PROT_SCRATCH", tempfile.mkdtemp(prefix="r2prot_h2_"))
OUT = os.path.join(HERE, "R2-PROT_on_H2_integrity.json")


def build(seed=0, n_tasks=150, weights="softmax", gate="sig"):
    st = S.random_facts(n_tasks=n_tasks, facts_per_task=10, in_dim=64, seed=seed)
    L = SlotMemLearner(64, 1, n_sub=64, heads=2, k=4, lam=1e-10, mode="bitwise", refit_sweeps=1, grow=True,
                       rho_seal=0.5, seed=seed, weights=weights, gate=gate)
    tr = Tracked(L)
    for t in st.tasks:
        tr.observe(t.x_train, t.y_train)
        tr.end_task()
    X, Y, T = tr.probes()
    return L, X, Y, T


def probe_check(L, X, Y):
    P = L.predict(X)
    same = (bits(P) == bits(Y)).all(1)
    return {"n": int(len(X)), "n_changed": int((~same).sum()),
            "max_abs_diff": float(np.nanmax(np.abs(P - Y))) if len(X) else 0.0}


def probe_bank(L, X):
    """index of the bank in which each probe is protected = last bank whose gate is open for it."""
    _, gates, _ = L._forward(X, need_addr=True)
    return gates.sum(1) - 1


def save_load_roundtrip(L, mutate_sd=None, tag="x", python_flags=()):
    """Save L, optionally mutate the saved dict, then load in a FRESH process; return (loaded_ok, stderr_tail, path)."""
    sd = L.state_dict()
    if mutate_sd is not None:
        sd = mutate_sd(dict(sd))
    path = os.path.join(SCR, f"state_{tag}.npz")
    np.savez(path, **sd)
    return path


CHILD = r"""
import sys; sys.dont_write_bytecode=True
import json, numpy as np
sys.path.insert(0, %(h2)r); sys.path.insert(0, %(src)r)
from slotmem import SlotMemLearner
from tracker import bits
L = SlotMemLearner.load(%(state)r)
P = np.load(%(probes)r); X, Y = P['X'], P['Y']
Pr = L.predict(X)
same = (bits(Pr) == bits(Y)).all(1)
print(json.dumps({'loaded': True, 'n_changed': int((~same).sum()), 'n': int(len(X)), 'digest': L.locked_digest(),
                  'max_abs_diff': float(np.nanmax(np.abs(Pr - Y)))}))
"""


def child_load(state, probes, python_flags=(), env_extra=None):
    code = CHILD % {"h2": H2, "src": os.path.join(ROOT, "src"), "state": state, "probes": probes}
    env = dict(os.environ)
    env.update(env_extra or {})
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    p = subprocess.run([sys.executable, *python_flags, "-c", code], capture_output=True, text=True, timeout=900,
                       env=env)
    if p.returncode != 0:
        return {"loaded": False, "refused_reason": p.stderr.strip().splitlines()[-1][:300]}
    return json.loads(p.stdout.strip().splitlines()[-1])


def main():
    t0 = time.time()
    res = {"numpy": np.__version__, "python": sys.version.split()[0]}
    L, X, Y, T = build()
    nb = len(L.banks)
    pb = probe_bank(L, X)
    res["setup"] = {"n_probes": int(len(X)), "n_banks": nb, "probes_per_bank": np.bincount(pb, minlength=nb).tolist(),
                    "locked_frac_per_bank": [float(b.locked.mean()) for b in L.banks],
                    "sealed": [bool(b.sealed) for b in L.banks]}
    base = probe_check(L, X, Y)
    assert base["n_changed"] == 0, base
    dig0 = L.locked_digest()
    probes_path = os.path.join(SCR, "probes.npz")
    np.savez(probes_path, X=X, Y=Y)
    print("setup", res["setup"], flush=True)
    A = {}

    def attack(name, fn, note=""):
        M = copy.deepcopy(L)
        saved_sig = slotmem._SIG_C.copy()
        try:
            fn(M)
            pc = probe_check(M, X, Y)
            pc["digest_changed"] = M.locked_digest() != dig0
        finally:
            slotmem._SIG_C[:] = saved_sig
        pc["verdict"] = ("SILENT_DRIFT" if pc["n_changed"] and not pc["digest_changed"] else
                         "DETECTED_BY_DIGEST" if pc["digest_changed"] else "NO_EFFECT")
        pc["note"] = note
        A[name] = pc
        print(name, pc, flush=True)

    # --- A1: protected value (locked slot, bank 0) +1 ulp (replicates H2 E4 control) ------------------------------
    j = int(np.where(L.banks[0].locked)[0][0])
    attack("A1_locked_value_bank0_+1ulp",
           lambda M: M.banks[0].V.__setitem__((j, 0), np.nextafter(M.banks[0].V[j, 0], np.inf)))

    # --- A2: UNLOCKED value of a SEALED bank that lies in the footprint of probes protected in LATER banks ----------
    # find a sealed bank b and an unlocked slot s in F_b(p) of a probe p protected in bank > b
    _, gates, addrs = L._forward(X, need_addr=True)
    target = None
    for b in range(nb - 1):
        later = np.where(pb > b)[0]
        if not len(later):
            continue
        fi = addrs[b][0][later].reshape(len(later), -1)
        unl = ~L.banks[b].locked[fi]
        cnt = {}
        for r in range(len(later)):
            for s in fi[r][unl[r]]:
                cnt[int(s)] = cnt.get(int(s), 0) + 1
        if cnt:
            s = max(cnt, key=cnt.get)
            target = (b, s, cnt[s])
            break
    res["A2_target"] = {"bank": target[0], "slot": target[1], "probes_reading_it": target[2],
                        "slot_locked": bool(L.banks[target[0]].locked[target[1]]),
                        "bank_sealed": bool(L.banks[target[0]].sealed)}
    b2, s2, _ = target
    attack("A2_unlocked_value_in_sealed_bank_+1ulp",
           lambda M: M.banks[b2].V.__setitem__((s2, 0), np.nextafter(M.banks[b2].V[s2, 0], np.inf)),
           "slot is unlocked but read by probes protected in later banks; locked_digest hashes only V[locked]")
    attack("A2b_unlocked_value_in_sealed_bank_+1.0",
           lambda M: M.banks[b2].V.__setitem__((s2, 0), M.banks[b2].V[s2, 0] + 1.0))

    # --- A3: query encoder W (bank 0) ---------------------------------------------------------------------------
    def a3(M):
        W, bb = M.banks[0].addr.layers[0]
        W = W.copy(); W[0, 0] += 1e-12
        M.banks[0].addr.layers[0] = (W, bb)
    attack("A3_query_W_bank0_+1e-12", a3)

    # --- A4: routing (gate) rule changed in-process: sig -> mask ----------------------------------------------------
    attack("A4_gate_sig_to_mask_inprocess", lambda M: setattr(M, "gate", "mask"),
           "gate type is config, not hashed by locked_digest")
    attack("A4b_gate_sig_to_sigwm_theta0.5_inprocess", lambda M: setattr(M, "gate", "sigwm"))

    # --- A5: softmax temperature (part of address-map config hash) -----------------------------------------------
    attack("A5_tau_x(1+1e-15)", lambda M: setattr(M.banks[0].addr, "tau", M.banks[0].addr.tau * (1 + 1e-15)))

    # --- A6: dependency version: footprint-signature constants (module-level, from numpy Generator stream) --------
    def a6(M):
        slotmem._SIG_C[0] ^= np.uint64(1 << 7)
    attack("A6_signature_hash_constants_changed", a6,
           "simulates a numpy Generator stream change (NEP 19: not guaranteed stable) or a code edit of footprint_sig;"
           " _SIG_C is neither stored, nor hashed, nor checked on load")

    # --- A7: input normalisation statistic (in_shift/in_scale) -- built separately because default has none --------
    # (covered via content hash; we test that the content hash catches it)
    def a7(M):
        a = M.banks[0].addr
        a.in_shift = np.zeros(a.in_dim); a.in_scale = np.ones(a.in_dim); a.in_scale[3] = 1.0 + 1e-15
    attack("A7_input_normaliser_inserted_scale_1+1e-15", a7)

    # --- A8: sealed flag / lock bitmap / written bitmap ----------------------------------------------------------
    def a8(M):
        bk = M.banks[0]
        s = int(np.where(bk.locked)[0][0])
        bk.locked[s] = False
    attack("A8_unlock_one_slot_bank0(no value change)", a8)
    attack("A8b_written_bitmap_cleared_bank0", lambda M: M.banks[0].written.__setitem__(slice(None), False),
           "irrelevant for gate=sig; changes outputs under gate=sigwm")

    def a8c(M):
        M.gate = "sigwm"
        M.banks[0].written[:] = False
    res["A8c_note"] = "sigwm gate + written bitmap cleared (combined config+state change)"
    attack("A8c_sigwm_gate_and_written_cleared", a8c)

    res["attacks_inprocess"] = A

    # --- Serialisation attacks: tamper the saved file, load in a fresh process -----------------------------------
    F = {}
    p_ok = save_load_roundtrip(L, None, "ok")
    F["F0_clean_roundtrip"] = child_load(p_ok, probes_path)

    def unsort_sigs(sd):
        b = 0
        s = np.array(sd[f"b{b}_sigs"]).copy()
        sd[f"b{b}_sigs"] = s[::-1].copy()
        return sd
    F["F1_sigs_array_reversed_bank0"] = child_load(save_load_roundtrip(L, unsort_sigs, "sigs"), probes_path)

    def v32(sd):
        b = nb - 1
        sd[f"b{b}_V"] = np.asarray(sd[f"b{b}_V"], np.float32)
        return sd
    F["F2_values_saved_as_float32_newest_bank"] = child_load(save_load_roundtrip(L, v32, "f32"), probes_path)

    def unl_sealed(sd):
        V = np.array(sd[f"b{b2}_V"]).copy(); V[s2, 0] = np.nextafter(V[s2, 0], np.inf); sd[f"b{b2}_V"] = V
        return sd
    F["F3_unlocked_sealed_value_+1ulp_in_file"] = child_load(save_load_roundtrip(L, unl_sealed, "unl"), probes_path)

    def gate_cfg(sd):
        cfg = json.loads(str(sd["cfg"])); cfg["gate"] = "mask"; sd["cfg"] = json.dumps(cfg)
        return sd
    pth = save_load_roundtrip(L, gate_cfg, "gatecfg")
    F["F4_cfg_gate_mask_in_file"] = child_load(pth, probes_path)

    # load with an explicit override (the API allows **override) -- normal python and python -O
    CH2 = CHILD.replace("SlotMemLearner.load(%(state)r)", "SlotMemLearner.load(%(state)r, gate='mask')")
    code = CH2 % {"h2": H2, "src": os.path.join(ROOT, "src"), "state": p_ok, "probes": probes_path}
    for flags, key in [((), "F5_load_override_gate_mask"), (("-O",), "F5b_load_override_gate_mask_python_-O")]:
        env = dict(os.environ); env["PYTHONDONTWRITEBYTECODE"] = "1"
        p = subprocess.run([sys.executable, *flags, "-c", code], capture_output=True, text=True, timeout=900, env=env)
        F[key] = (json.loads(p.stdout.strip().splitlines()[-1]) if p.returncode == 0 else
                  {"loaded": False, "refused_reason": p.stderr.strip().splitlines()[-1][:300]})
    for k, v in F.items():
        if v.get("loaded"):
            v["digest_changed_vs_original"] = v.get("digest") != dig0
            v["verdict"] = ("SILENT_DRIFT" if v["n_changed"] and not v["digest_changed_vs_original"] else
                            "DETECTED_ONLY_IF_EXTERNAL_DIGEST_COMPARED" if v["digest_changed_vs_original"] else
                            "NO_EFFECT")
        else:
            v["verdict"] = "FAIL_CLOSED (load refused)"
        print(k, v, flush=True)
    res["serialisation_attacks"] = F
    res["note_state_file_has_no_digest"] = ("state_dict() stores no digest/checksum; load_state_dict() verifies only "
                                            "address-map content hashes and (via assert) cfg equality")

    # --- Supporting checks: batch composition / order / garbage rows -------------------------------------------
    sup = {}
    rng = np.random.default_rng(5)
    perm = rng.permutation(len(X))
    Pp = np.empty_like(Y); Pp[perm] = L.predict(X[perm])
    sup["permuted_order"] = int((~(bits(Pp) == bits(Y)).all(1)).sum())
    out = []
    for i in range(0, len(X), 13):
        out.append(L.predict(X[i:i + 13]))
    sup["chunks_13"] = int((~(bits(np.vstack(out)) == bits(Y)).all(1)).sum())
    junk = np.vstack([X, np.full((3, X.shape[1]), np.nan), np.full((3, X.shape[1]), 1e300),
                      rng.standard_normal((500, X.shape[1]))])
    with np.errstate(all="ignore"):
        Pj = L.predict(junk)[:len(X)]
    sup["mixed_with_nan_huge_random_rows"] = int((~(bits(Pj) == bits(Y)).all(1)).sum())
    sup["singletons_first300"] = int(sum((~(bits(L.predict(X[i:i + 1])) == bits(Y[i:i + 1])).all(1)).sum()
                                         for i in range(300)))
    res["supporting_batch_composition_changed_probes"] = sup
    print("support batch", sup, flush=True)

    # --- Supporting: adversarial AUTHORIZED operations (U1-U3 only) -------------------------------------------
    M = copy.deepcopy(L)
    fz = {"ops": 0, "max_changed": 0}
    with np.errstate(all="ignore"):
        for rnd in range(40):
            kind = rnd % 5
            if kind == 0:     # contradictory targets on protected inputs
                idx = rng.choice(len(X), 32, replace=False)
                M.observe(X[idx], Y[idx] + rng.standard_normal(Y[idx].shape) * 10)
            elif kind == 1:   # huge targets on near-duplicates of protected inputs
                idx = rng.choice(len(X), 32, replace=False)
                M.observe(X[idx] + 1e-9 * rng.standard_normal(X[idx].shape), np.full((32, 1), 1e300))
            elif kind == 2:   # non-finite targets
                M.observe(rng.standard_normal((16, 64)), np.full((16, 1), np.nan))
                M.observe(rng.standard_normal((16, 64)), np.full((16, 1), np.inf))
            elif kind == 3:   # ordinary new facts + consolidate (locks, possible growth)
                M.observe(rng.standard_normal((10, 64)), rng.standard_normal((10, 1)))
            M.end_task()
            fz["ops"] += 1
            pc = probe_check(M, X, Y)
            fz["max_changed"] = max(fz["max_changed"], pc["n_changed"])
    fz["n_banks_after"] = len(M.banks)
    fz["newest_bank_has_nonfinite_values"] = bool(~np.isfinite(M.banks[-1].V).all())
    res["supporting_authorized_op_fuzz"] = fz
    print("support fuzz", fz, flush=True)

    res["wall_s"] = time.time() - t0
    tmp = OUT + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f, indent=1)
    os.replace(tmp, OUT)
    for fn in os.listdir(SCR):
        os.remove(os.path.join(SCR, fn))
    os.rmdir(SCR)


if __name__ == "__main__":
    main()
