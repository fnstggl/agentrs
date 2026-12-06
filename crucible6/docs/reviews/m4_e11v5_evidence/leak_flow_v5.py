"""Reviewer's C18 complement: information flow, not byte matching.

(1) Differential test on the C18 world (family M4-regulatory, v3 base, seed 7,000,001): the learner's reset
    observation is built exactly as the simulator builds it (env.observe on public_params + the simulator-side
    sensing input). Each withheld key is perturbed in turn, keeping the same state; the observation channels that change
    are recorded. A change through a channel the contract does not declare as a measurement of that key is an
    undeclared, transformed exposure, which a byte scan cannot see.
(2) Scanner power: transformed copies of a real hidden row (the forms an observation channel could carry) are
    planted in a buffer and scanned with leak.scan_bytes; which forms are found.
(3) Threshold: which hidden keys keep no informative pattern at all under MIN_PATTERN/MIN_DISTINCT (16, 6), and
    under (16, 4).
Usage: python leak_flow_v5.py <out.json>"""
import json, sys
import numpy as np
from crucible6 import gen, schema
import importlib
OB = importlib.import_module("crucible6.env.observe")
from crucible6.env.public import public_params, cell_solid, sensing_v3, WITHHELD
from crucible6.gen.families4 import family_config
from crucible6.iso import leak

def obs_of(cfg, p, s):
    pp = public_params(p)
    if getattr(cfg, "m3", None) is not None:
        o = OB.observe(np, cfg, pp, s, sensing=sensing_v3(cfg, p, s))
    else:
        o = OB.observe(np, cfg, pp, s, solid=cell_solid(np, cfg, p, s))
    return {"grid": np.asarray(o["grid"]), "vec": np.asarray(o["vec"])}

def perturbations(a, rng):
    a = np.asarray(a)
    out = []
    if a.size == 0:
        return out
    if a.dtype.kind in "iu":
        out.append(("plus1", a + 1))
        if a.ndim >= 1 and a.shape[0] > 1:
            out.append(("roll0", np.roll(a, 1, axis=0)))
        out.append(("rand", rng.integers(int(a.min()) if a.size else 0, int(a.max()) + 2, size=a.shape).astype(a.dtype)))
    elif a.dtype.kind == "f":
        out.append(("scale", a * 1.5 + 0.25))
    elif a.dtype.kind == "b":
        out.append(("flip", ~a))
    return out

def main(out_path):
    fam, seed = "M4-regulatory", 7_000_001
    cfg = family_config(fam, m4=None)
    p, s, rep, used = gen.generate_admitted(cfg, seed)
    p = {k: np.asarray(v) for k, v in p.items()}
    gnames, vnames = list(schema.obs_grid_channels(cfg)), list(schema.obs_vec_fields(cfg))
    base = obs_of(cfg, p, s)
    res = {"family": fam, "seed": seed, "seed_used": int(used), "m3": getattr(cfg, "m3", None) is not None,
           "grid_shape": list(base["grid"].shape), "vec_shape": list(base["vec"].shape), "keys": {}}
    rng = np.random.default_rng(11)
    for k in sorted(p):
        if k not in WITHHELD:
            continue
        rec = {}
        for name, a2 in perturbations(p[k], rng):
            q = dict(p); q[k] = a2
            try:
                o = obs_of(cfg, q, s)
            except Exception as e:  # noqa: BLE001
                rec[name] = {"error": type(e).__name__}
                continue
            gch = sorted({gnames[int(i)] for i in np.argwhere(o["grid"] != base["grid"])[:, -1]}) if o["grid"].shape == base["grid"].shape else ["<shape>"]
            vch = sorted({vnames[int(i)] for i in np.argwhere(o["vec"] != base["vec"])[:, -1]}) if o["vec"].shape == base["vec"].shape else ["<shape>"]
            rec[name] = {"grid_channels_changed": gch, "vec_fields_changed": vch}
        res["keys"][k] = rec
    # (2) scanner power on transformed copies of a real hidden row
    pats = leak.param_patterns([p], cfg)
    res["n_patterns"] = len(pats)
    tgt_key = next((k for k in ("rx_delta_e", "rx_activation", "species_mu") if k in p and np.asarray(p[k]).size >= 4), None)
    row = np.asarray(p[tgt_key]).ravel().astype(np.int32)
    forms = {
        "verbatim_int32": row.tobytes(),
        "as_float32": row.astype("<f4").tobytes(),
        "scaled_float32_div16": (row / 16.0).astype("<f4").tobytes(),
        "scaled_float32_div64": (row / 64.0).astype("<f4").tobytes(),
        "int16": row.astype("<i2").tobytes(),
        "int8_clipped": np.clip(row, -128, 127).astype("i1").tobytes(),
        "decimal_text": ",".join(str(int(x)) for x in row).encode(),
        "reversed": row[::-1].tobytes(),
        "plus_one": (row + 1).tobytes(),
        "first_half_only": row[: max(1, row.size // 2)].tobytes(),
        "single_value": row[:1].tobytes(),
        "interleaved_every_4th_f32": np.stack([row.astype("<f4")] + [np.zeros(row.size, "<f4")] * 3, axis=1).tobytes(),
    }
    noise = np.random.default_rng(3).integers(0, 256, 4096, dtype=np.uint8).tobytes()
    res["scanner_power"] = {"row": f"{tgt_key} ({row.size} values)", "forms": {}}
    for name, b in forms.items():
        res["scanner_power"]["forms"][name] = {"bytes": len(b), "found": bool(leak.scan_bytes(noise + b + noise, pats))}
    # (3) keys with no informative pattern
    def keys_with_patterns(min_len, min_distinct):
        old = (leak.MIN_PATTERN, leak.MIN_DISTINCT)
        leak.MIN_PATTERN, leak.MIN_DISTINCT = min_len, min_distinct
        try:
            ps = leak.param_patterns([p], cfg)
        finally:
            leak.MIN_PATTERN, leak.MIN_DISTINCT = old
        have = sorted({n.split("/", 1)[1].split("[")[0].split(":")[0] for n, _ in ps})
        return len(ps), have
    hidden_present = sorted(k for k in p if k in schema.HIDDEN_PARAMS)
    thr = {}
    for ml, md in ((16, 6), (16, 4), (8, 4), (4, 2)):
        n, have = keys_with_patterns(ml, md)
        thr[f"{ml},{md}"] = {"n_patterns": n, "keys_without_any_pattern": [k for k in hidden_present if k not in have]}
    res["threshold"] = thr
    res["hidden_present"] = hidden_present
    res["sizes"] = {k: [str(np.asarray(p[k]).dtype), list(np.asarray(p[k]).shape)] for k in hidden_present}
    json.dump(res, open(out_path, "w"), indent=1, default=str)
    print(json.dumps({"keys_changing_obs": {k: sorted({c for r in v.values() if "grid_channels_changed" in r for c in r["grid_channels_changed"] + r["vec_fields_changed"]}) for k, v in res["keys"].items()},
                      "scanner_power": {k: v["found"] for k, v in res["scanner_power"]["forms"].items()},
                      "threshold": res["threshold"]}, indent=1, default=str))

if __name__ == "__main__":
    main(sys.argv[1])
