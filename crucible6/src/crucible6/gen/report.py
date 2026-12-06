"""Generator report: admission rate, rejection reasons, reaction counts, topology variety per budget, E6 novelty.

    CUDA_VISIBLE_DEVICES="" taskset -c 24-111 python -m crucible6.gen.report --seeds 200 --procs 16 [--out f.json]

Run under taskset: worker processes inherit the CPU affinity. Numbers go into docs/status/CD.json.
"""
from __future__ import annotations

import argparse
import collections
import dataclasses
import json
import time
from multiprocessing import Pool

from ..config import ChemistryBudget, WorldConfig
from . import fingerprint as fp
from .admission import admit
from .chemistry import generate_chemistry
from .schema2 import v2_config
from .world import generate, initial_state


def _budget(**kw) -> WorldConfig:
    return WorldConfig(chemistry=dataclasses.replace(ChemistryBudget(), **kw))


BUDGETS = {
    "K4": _budget(n_species=4),
    "default": WorldConfig(),
    "K8": _budget(n_species=8),
    "K10_R12": _budget(n_species=10, n_reactions=12),
    "NA4_M4_K10_R12": _budget(n_atoms=4, max_atoms_per_species=4, n_species=10, n_reactions=12),
    "ood_NA5_M5_K10": _budget(n_atoms=5, max_atoms_per_species=5, n_species=10),
}


def _admit_one(seed: int, v2: bool = False):
    cfg = v2_config() if v2 else WorldConfig()
    p = generate(cfg, seed)
    rep = admit(cfg, p, initial_state(cfg, p, seed))
    extra = rep["details"].get("m2", {})
    return (seed, rep["admitted"], rep["reasons"], int(p["rx_reactants"].shape[0]),
            extra.get("fraction_ticks_with_firing"), extra.get("inhibitory_excitable_exists"))


def _admit_one_v2(seed: int):
    return _admit_one(seed, True)


def admission_stats(n_seeds: int, procs: int, v2: bool = False) -> dict:
    with Pool(procs) as pool:
        res = pool.map(_admit_one_v2 if v2 else _admit_one, range(n_seeds))
    reasons = collections.Counter(r for _, ok, rs, *_ in res if not ok for r in rs)
    first = collections.Counter(rs[0] for _, ok, rs, *_ in res if not ok)
    out = {"seeds": f"0..{n_seeds - 1}", "admitted": sum(r[1] for r in res), "n": n_seeds,
           "rate": sum(r[1] for r in res) / n_seeds, "rejection_reason_counts": dict(reasons),
           "rejected_first_reason": dict(first),
           "n_reactions_hist": dict(sorted(collections.Counter(r[3] for r in res).items()))}
    if v2:
        fr = sorted(r[4] for r in res if r[4] is not None)
        out["median_fraction_ticks_with_firing"] = fr[len(fr) // 2] if fr else None
        out["worlds_with_inhibitory_excitable_composition"] = sum(bool(r[5]) for r in res)
    return out


def structure_stats(n_seeds: int) -> dict:
    out = {}
    for name, cfg in BUDGETS.items():
        cs = [generate_chemistry(cfg, s) for s in range(n_seeds)]
        cands = sorted(int(c["n_candidates"]) for c in cs)
        motifs = {fp.reaction_motif(c, r) for c in cs for r in range(c["rx_reactants"].shape[0])}
        out[name] = {"distinct_topologies_WL": len({fp.topology_hash(c) for c in cs}),
                     "distinct_world_fingerprints": len({fp.world_fingerprint(c) for c in cs}),
                     "distinct_reaction_motifs": len(motifs),
                     "median_candidates": cands[len(cands) // 2],
                     "worlds_without_candidates": sum(c == 0 for c in cands),
                     "budget": dataclasses.asdict(cfg.chemistry)}
    return out


def e6_stats(n_default: int = 500, n_ood: int = 200) -> dict:
    default = [generate_chemistry(WorldConfig(), s) for s in range(n_default)]
    ood = [generate_chemistry(BUDGETS["ood_NA5_M5_K10"], 10 ** 6 + s) for s in range(n_ood)]
    seen_simple = {fp.simple_fingerprint(c) for c in default}
    seen_sets = {fp.world_fingerprint(c)[0] for c in default}
    dmot = {fp.reaction_motif(c, r) for c in default for r in range(c["rx_reactants"].shape[0])}
    with_rx = [c for c in ood if c["rx_reactants"].shape[0] > 0]
    return {"default_worlds": n_default, "ood_worlds": n_ood, "ood_with_reactions": len(with_rx),
            "ood_simple_fingerprint_unseen": sum(fp.simple_fingerprint(c) not in seen_simple for c in ood),
            "ood_motif_multiset_unseen": sum(fp.world_fingerprint(c)[0] not in seen_sets for c in with_rx),
            "ood_worlds_with_unseen_motif": sum(any(fp.reaction_motif(c, r) not in dmot
                                                    for r in range(c["rx_reactants"].shape[0])) for c in with_rx)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=200)
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--out", default=None)
    ap.add_argument("--skip-admission", action="store_true")
    ap.add_argument("--v2", action="store_true", help="admission rate of default v2 worlds only")
    args = ap.parse_args(argv)
    t0 = time.time()
    if args.v2:
        rep = {"admission_default_v2": admission_stats(args.seeds, args.procs, v2=True),
               "wall_s": round(time.time() - t0, 1)}
        print(json.dumps(rep, indent=1))
        if args.out:
            with open(args.out, "w") as f:
                f.write(json.dumps(rep, indent=1) + "\n")
        return
    rep = {"structure_200_seeds": structure_stats(args.seeds), "e6": e6_stats()}
    if not args.skip_admission:
        rep["admission_default"] = admission_stats(args.seeds, args.procs)
    rep["wall_s"] = round(time.time() - t0, 1)
    text = json.dumps(rep, indent=1)
    print(text)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
