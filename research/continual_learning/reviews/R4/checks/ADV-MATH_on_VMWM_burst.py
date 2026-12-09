"""ADV-MATH (Round 4): short observation-fault bursts against VMWM's change core (G9 bounded influence, G4 widened null).

Uses SYN-MECH's own prototype `reviews/R3/SYN-MECH/checks/cd_suite.py` (VMWMCore, imported read-only, no bytecode) on
its well-specified 'null' world (one mechanism, never changes; any spawn is false). At t0 = 1500 the observation of
var0 is corrupted for k consecutive steps, then returns to normal:
  freeze  - the sensor repeats its last reading (stuck value)
  offset  - the reading is the true value + 1.0 (= 20 noise sd; a calibration fault)
  zero    - the sensor reads 0.0
These are observation-reliability episodes (DIRECTIVE §15 step 1), not new mechanisms. G9 caps ONE observation's
influence; the question is how many faulty observations create a version. Seeds 1-3 (the prototype's held-out seeds).
Output: ADV-MATH_on_VMWM_burst.json (atomic, resumable) and stdout.
"""
import importlib.util, json, math, os, sys, time
sys.dont_write_bytecode = True
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.abspath(os.path.join(HERE, "..", "..", "R3", "SYN-MECH", "checks", "cd_suite.py"))
spec = importlib.util.spec_from_file_location("cd_suite_ro", SRC)
cd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cd)
OUT = os.path.join(HERE, "ADV-MATH_on_VMWM_burst.json")
T0, KS, KINDS, SEEDS = 1500, (1, 2, 3, 5, 10, 20, 40), ("freeze", "offset", "zero"), (1, 2, 3)


def run(kind, k, seed):
    rng = np.random.default_rng(seed)
    lib = cd.make_fml("FML")                      # feature bank only
    nP = len(lib.sets)
    pidx = rng.integers(nP, size=(cd.J, 2))
    W = rng.normal(0, cd.SW, size=(cd.J, 2, lib.F))
    core = cd.VMWMCore(lib.sets, lib.logpi, lib.F)
    last = 0.0
    for t in range(cd.N):
        s = rng.uniform(-1, 1, cd.J); a = rng.uniform(-1, 1, 2)
        phi = lib.fb(s[None], a[None])[:, 0, :]
        mu = np.array([phi[pidx[j, 0]] @ W[j, 0] for j in range(cd.J)])
        y = mu + cd.SIG * rng.standard_normal(cd.J)
        y0 = float(y[0])
        if T0 <= t < T0 + k:
            y0 = last if kind == "freeze" else (float(mu[0]) + 1.0 if kind == "offset" else 0.0)
        else:
            last = y0
        core.predict(phi)
        core.step(phi, y0)
    ev = [(int(e[0]), e[1]) for e in core.events]
    after = [e for e in ev if e[0] >= T0]
    return dict(kind=kind, k=k, seed=seed, versions=len(core.versions),
                spawns_after_t0=sum(1 for e in after if 'spawn' in e[1]),
                drift_episodes_after_t0=sum(1 for e in after if e[1] == 'drift_start'),
                switches_after_t0=sum(1 for e in after if e[1] == 'switch'),
                events_after_t0=after[:12], spawns_before_t0=sum(1 for e in ev if e[0] < T0 and 'spawn' in e[1]))


def main():
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    t_start = time.time()
    for kind in KINDS:
        for k in KS:
            for seed in SEEDS:
                key = f"{kind}|{k}|{seed}"
                if key in res:
                    continue
                r = run(kind, k, seed)
                res[key] = r
                with open(OUT + ".tmp", "w") as f:
                    json.dump(res, f, indent=1)
                os.replace(OUT + ".tmp", OUT)
                print(key, r["versions"], r["spawns_after_t0"], r["drift_episodes_after_t0"], r["events_after_t0"][:4],
                      f"{time.time() - t_start:.0f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
