"""Bit-identity of EXISTING world families (WS-CD, L2 variant work): params, initial state and a reference trajectory
hash per (config, seed), plus the generator source hash. Run against two source trees (e.g. a pristine export of
origin/feat and the branch) and compare the JSON outputs; tests/data/l2_cd_bitident_golden.json holds the origin/feat
values that tests/test_gen_l2.py recomputes.

    PYTHONPATH=<tree>/src python scripts/l2_cd_bitident.py --out OUT.json [--admitted]

--admitted also hashes gen.generate_admitted of the three M4 families (N13 gate on; about 2 CPU-min).
"""
from __future__ import annotations

import argparse
import hashlib
import json

import numpy as np

SEEDS = (11, 202, 3003)
TICKS = 48


def configs():
    from crucible6.config import M2Config, M3Config, WorldConfig
    from crucible6.gen import families, families4, m3levels
    out = {"v1-default": WorldConfig(), "v1-12x12": WorldConfig(height=12, width=12, n_agents=2),
           "v2-16x16": WorldConfig(height=16, width=16, m2=M2Config()),
           "v3-16x16": WorldConfig(height=16, width=16, m2=M2Config(), m3=M3Config()),
           "v3-emit-v1base": WorldConfig(height=16, width=16, m3=M3Config.emit_control()),
           "m3-L1i": m3levels.l1i_cfg(), "m3-L1i-r": m3levels.l1ir_cfg()}
    for f in families.FAMILIES:
        out[f"m3-{f}"] = families.family_config(f)
    for f in families4.FAMILIES4:
        out[f] = families4.family_config(f)
    return out


def digest(fields, values) -> str:
    h = hashlib.sha256()
    for name, dtype, shape in fields:
        a = np.ascontiguousarray(np.asarray(values[name]))
        h.update(f"{name}|{a.dtype.str}|{a.shape}|".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def world_hashes(cfg, seed: int) -> dict:
    from crucible6 import gen, ref, schema
    p = gen.generate(cfg, seed)
    s = gen.initial_state(cfg, p, seed)
    R, S = p["rx_reactants"].shape[0], p["src_species"].shape[0]
    pf, sf = schema.param_fields(cfg, R, S), schema.state_fields(cfg)
    out = {"spec_hash": cfg.spec_hash(seed), "params": digest(pf, p), "state0": digest(sf, s)}
    g = np.random.default_rng([seed, 7])
    A, n_act = cfg.n_agents, schema.n_actions(cfg)
    m3 = getattr(cfg, "m3", None)
    Bw = schema.utter_bandwidth(cfg) if m3 is not None else 0
    th = hashlib.sha256()
    for _ in range(TICKS):
        a = g.integers(0, n_act, A).astype(np.int32)
        u = None
        if m3 is not None and Bw > 0:
            u = (g.integers(1, cfg.n_symbols + 1, (A, Bw)) * (g.random((A, Bw)) < 0.5)).astype(np.int32)
        s, ev = ref.step(cfg, p, s, a, u) if u is not None else ref.step(cfg, p, s, a)
        th.update(digest(sf, s).encode())
        th.update(json.dumps({k: np.asarray(v).tolist() for k, v in sorted(ev.items())}).encode())
    out["trajectory"] = th.hexdigest()
    return out


def admitted_hashes(name: str, seed: int) -> dict:
    from crucible6 import gen, schema
    from crucible6.gen import families4
    cfg = families4.family_config(name)
    p, s, rep, used = gen.generate_admitted(cfg, seed)
    R, S = p["rx_reactants"].shape[0], p["src_species"].shape[0]
    return {"seed_used": int(used), "params": digest(schema.param_fields(cfg, R, S), p),
            "state0": digest(schema.state_fields(cfg), s),
            "report": hashlib.sha256(json.dumps(rep, sort_keys=True, default=str).encode()).hexdigest()}


def compute(admitted: bool = False) -> dict:
    from crucible6.env.pool import generator_source_hash
    res = {"generator_source_hash": generator_source_hash(), "ticks": TICKS, "worlds": {}}
    for name, cfg in configs().items():
        res["worlds"][name] = {str(sd): world_hashes(cfg, sd) for sd in SEEDS}
    if admitted:
        from crucible6.gen import families4
        res["admitted"] = {f: admitted_hashes(f, 4242) for f in families4.FAMILIES4}
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--admitted", action="store_true")
    a = ap.parse_args()
    r = compute(a.admitted)
    with open(a.out, "w") as f:
        json.dump(r, f, indent=1, sort_keys=True)
    print(r["generator_source_hash"], len(r["worlds"]), "configs")
