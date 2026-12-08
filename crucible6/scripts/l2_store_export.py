#!/usr/bin/env python
"""Export a training run's learner-side transition samples (scripts/l2_train.py --transition-store, transitions/)
as a ``crucible6/l2-transition-store/v1`` store (evalx.l2.store; D6-74 ruling 8: WS-EL produces the store from
TRAINING episodes only, with the training-pool seeds in the header). LEARNER SIDE: it reads only the run directory
(the learner's own observations, own actions and the training pool's seeds) and writes one .npz file.

    python crucible6/scripts/l2_store_export.py --run RUN_DIR --out STORE.npz [--max-update U]

Mapping (per stored window; windows never cross an episode start, so no entry is missing):
  key_bins     the window's bins at t at the store's key cells (the registered cells of the default QuerySpec)
  actions      the agent's own actions t .. t + h_max - 1 (h_max = max of the QuerySpec horizons)
  future_bins  bins at t + h at the target cells, h in the QuerySpec horizons
  world        index into header pool.world_seeds (the run's training pool, seeds used)
  tick         the world's episode tick at t
  slot         the agent slot
The run's store horizons must include every QuerySpec horizon. A shuffled-mechanism run is refused (its windows mix
programs). --max-update keeps windows from updates <= U only (e.g. to match a checkpoint).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))


def export(run: Path, out: Path, max_update: int = 0) -> dict:
    from flax import serialization
    from crucible6.evalx.l2.spec import DEFAULT_SPEC, registered_cells
    from crucible6.evalx.l2.store import StoreBuilder, TransitionStore
    from crucible6.gen import families4 as F4
    run = Path(run)
    ident = json.loads((run / "identity.json").read_text())
    if ident.get("shuffled_mechanism"):
        raise SystemExit("refusing: a shuffled-mechanism run's windows mix programs")
    st = ident.get("transition_store")
    if not st:
        raise SystemExit("the run has no transition store")
    horizons = [int(h) for h in DEFAULT_SPEC.horizons]
    if not set(horizons) <= set(int(h) for h in st["horizons"]) or max(st["horizons"]) != max(horizons):
        raise SystemExit(f"store horizons {st['horizons']} do not cover the query horizons {horizons}")
    family = ident["family"]
    if family.endswith("-L2"):
        from crucible6.gen import l2
        cfg = l2.family_config_l2(family)
    else:
        cfg = F4.family_config(family)
    if json.loads(cfg.to_json()) != ident["config"]["config_json"]:
        raise SystemExit("the run's world configuration differs from its family's")
    seeds = ident["train_pool"]["world_seeds"]
    source = (f"l2_train run {run.name}: identity sha256 "
              f"{hashlib.sha256((run / 'identity.json').read_bytes()).hexdigest()}, learner-side window samples "
              f"(TransitionStoreSpec k={st['k_per_update_per_device']} per device per update) of training rollouts")
    b = StoreBuilder(cfg, ident["train_pool"]["tag"], seeds, source, spec=DEFAULT_SPEC)
    kc = b.key_cells
    tc = b.target_cells
    if tc != [tuple(c) for c in registered_cells(cfg, DEFAULT_SPEC)]:
        raise SystemExit("unexpected target cells")
    parts = {k: [] for k in ("key_bins", "actions", "future_bins", "world", "tick", "slot")}
    shards = sorted((run / "transitions").glob("tr_*.msgpack"))
    for f in shards:
        body = serialization.msgpack_restore(f.read_bytes())
        fl = body["fields"]
        if "world" not in fl:
            raise SystemExit(f"{f.name}: no world / tick fields (store written by an older runner)")
        keep = np.ones(len(fl["update"]), bool) if not max_update else np.asarray(fl["update"]) <= int(max_update)
        if not keep.any():
            continue
        bins = np.asarray(fl["bins"])[keep]
        parts["key_bins"].append(np.stack([bins[:, r, c, :] for r, c in kc], axis=1))
        parts["future_bins"].append(np.stack(
            [np.stack([np.asarray(fl[f"target_h{h}"])[keep][:, r, c, :] for r, c in tc], axis=1) for h in horizons],
            axis=1))
        parts["actions"].append(np.asarray(fl["actions"])[keep][:, :max(horizons)].astype(np.int16))
        parts["world"].append(np.asarray(fl["world"])[keep].astype(np.int32))
        parts["tick"].append(np.asarray(fl["tick"])[keep].astype(np.int32))
        parts["slot"].append(np.asarray(fl["agent"])[keep].astype(np.int16))
    C = len(b.header["channel_names"])
    empty = {"key_bins": (0, len(kc), C), "actions": (0, max(horizons)), "future_bins": (0, len(horizons), len(tc), C),
             "world": (0,), "tick": (0,), "slot": (0,)}
    arr = {k: (np.concatenate(v) if v else np.zeros(empty[k])) for k, v in parts.items()}
    store = TransitionStore(dict(b.header, n=int(arr["key_bins"].shape[0])), **arr)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = store.to_bytes()
    out.write_bytes(data)
    return {"n": len(store), "shards": len(shards), "sha256": hashlib.sha256(data).hexdigest(),
            "pool": store.header["pool"]["tag"], "n_world_seeds": len(seeds), "max_update": int(max_update)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-update", type=int, default=0)
    a = ap.parse_args()
    print(json.dumps(export(Path(a.run), Path(a.out), a.max_update)), flush=True)


if __name__ == "__main__":
    main()
