#!/usr/bin/env python
"""L2 training pools at registration time (WS-CD; D6-72, D6-76, D6-78, D6-79): the M4-thermal-L2 training pool and
its shuffled-mechanism pool. NOT run at full size by CD; a registration runs it.

The sealed SAME and NOVEL-PARAM pools are NOT built here: the single sealing authority is crucible6.evalx.l2.sealed
(WS-N, D6-79). Its order: `sealed.init_splits(experiment)` mints the split salts BEFORE any training pool; this script
builds the training pool under `sealed.split_configs(...)["train"]` with those salts; after training, `sealed.mint`
mints SAME and NOVEL-PARAM with generator "crucible6.gen.l2:generate_admitted_l2", passing ``split=`` per sealed split
(D6-78 via gen.l2.shuffle_rule: shuffle readiness required for SAME, not for NOVEL-PARAM).

    # training pool + shuffled pool (split salts from the sealing authority; never printed)
    python crucible6/scripts/l2_pools.py train --out DIR --experiment EXP --sealed-root ROOT [--n 256] [--workers 16]
    # development measurement of a split configuration (public salts, development seeds)
    python crucible6/scripts/l2_pools.py dev --out DIR --which train|NOVEL-PARAM --public-salts [--n 16]

Designs (``--design``):
* ``novel-param`` (default): sealed.split_configs' layout: train = SAME = shape part A + exact part A, NOVEL-PARAM =
  shape part A + exact part B (gen.mechsplit.split_pair(cfg, "NOVEL-PARAM", salt ids)); salt ids
  sealed.split_salt_ids(experiment), or ``public:l2:s1`` / ``public:l2:s2`` with ``--public-salts`` (development only).
  Shuffle readiness on the training pool: candidates rejected only if they lie in the held-out NOVEL-PARAM region
  (gen.l2.shuffle_rule; the parts of each kept candidate are recorded per world).
* ``none``: no MechSplit (development and tests only).

Resumable: every world is written as worlds/<index>.npz + worlds/<index>.json (atomic replace; the JSON carries the
npz sha256) as soon as it is admitted; a rerun with the same arguments skips every complete world and refuses if the
configuration, seeds, shuffle rule or gen/l2 source differ from the recorded build header (build.json). A walk that
exhausts --max-tries is recorded (worlds/<index>.failed.json) and the build goes on; the pool is assembled only when
every world exists: the pool (npz + manifest with every world's admission record, l2_source_hash,
generator_source_hash, the design and the code commit), the shuffled pool, and SHA256SUMS LAST. Only counts are
printed.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import multiprocessing as mp
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

FAMILY = "M4-thermal-L2"
PUBLIC_SALT_IDS = ("public:l2:s1", "public:l2:s2")
TRAIN_TAG = "l2-train/v1"
DESIGNS = ("novel-param", "none")


class BuildError(RuntimeError):
    pass


# ---------------------------------------------------------------- configurations, salts, shuffle rule
def split_configs(design: str = "novel-param", public: bool = False, experiment: str | None = None,
                  family: str = FAMILY) -> dict:
    """{"train", "SAME", "NOVEL-PARAM"}: the sealing authority's layout (evalx.l2.sealed.split_configs) for an
    experiment, or the same layout under the published development salt ids; design "none": no split."""
    from crucible6.gen import mechsplit
    from crucible6.gen.l2 import family_config_l2
    base = family_config_l2(family)
    if design == "none":
        return {"train": base, "SAME": base, "NOVEL-PARAM": None}
    if design != "novel-param":
        raise BuildError(f"design must be one of {DESIGNS}")
    if public:
        tr, te = mechsplit.split_pair(base, "NOVEL-PARAM", PUBLIC_SALT_IDS)
        return {"train": tr, "SAME": tr, "NOVEL-PARAM": te}
    if not experiment:
        raise BuildError("sealed split salts need --experiment (evalx.l2.sealed.init_splits)")
    from crucible6.evalx.l2 import sealed
    return sealed.split_configs(base, experiment)


def shuffle_policy(cfgs: dict, which: str) -> dict:
    """The D6-78 rule of a pool (gen.l2.shuffle_rule), in picklable / JSON form."""
    import dataclasses as _dc
    from crucible6.gen.l2 import shuffle_rule
    cfg = cfgs[which if which != "SAME" else "SAME"]
    rule = shuffle_rule(cfg, which)
    held = None if rule["held_out"] is None else [_dc.asdict(m) for m in rule["held_out"]]
    return {"held_out": held, "require_shuffle": bool(rule["require_shuffle"])}


def salt_files(design: str, public: bool, experiment: str | None, sealed_root) -> list[str]:
    """The split-salt store workers load: the sealing authority's split_salts.json (registered in this process too);
    none for public salts or design "none"."""
    if public or design == "none":
        return []
    from crucible6.evalx.l2 import sealed
    root = sealed_root or sealed.SEALED_ROOT
    try:
        sealed.register_splits(experiment, root)
    except sealed.SealError as e:
        raise BuildError(str(e)) from None
    return [str(sealed.experiment_dir(experiment, root) / sealed.SPLIT_SALTS_FILE)]


# ---------------------------------------------------------------- resumable per-world build
def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _world_ok(wdir: Path, i: int) -> bool:
    j, z = wdir / f"{i:05d}.json", wdir / f"{i:05d}.npz"
    if not (j.is_file() and z.is_file()):
        return False
    try:
        return json.loads(j.read_text())["npz_sha256"] == _sha(z)
    except (ValueError, KeyError):
        return False


def _write_world(wdir: Path, i: int, params, state0, summary, programs) -> None:
    import io
    buf = io.BytesIO()
    arrays = {f"p/{k}": v for k, v in params.items()} | {f"s/{k}": v for k, v in state0.items()}
    arrays |= {f"alt/{j}": np.asarray(a, np.int32) for j, a in enumerate(programs)}
    np.savez_compressed(buf, **arrays)
    z = wdir / f"{i:05d}.npz"
    _atomic_bytes(z, buf.getvalue())
    _atomic_bytes(wdir / f"{i:05d}.json",
                  json.dumps({"index": i, "npz_sha256": _sha(z), "summary": summary}, default=int).encode())


MAX_TRIES = 65536       # registration builds: per requested seed (the family default, 8192, can be exhausted on
#                         split configurations: one NOVEL-PARAM-train development walk was)


def _job(args):
    i, cfg_json, seed, development, files, max_tries, held_out, require_shuffle = args
    from crucible6.gen.l2.pools import _build_one
    try:
        return (i,) + _build_one((cfg_json, seed, development, files, max_tries, held_out, require_shuffle))
    except RuntimeError as e:                         # walk exhausted: recorded, the build goes on
        return (i, None, None, {"seed_requested": int(seed), "max_tries": int(max_tries), "error": str(e)[:2000]},
                None)


def header(cfg, seeds, design: str, kind: str) -> dict:
    from crucible6.env.pool import generator_source_hash
    from crucible6.gen.l2 import l2_source_hash
    return {"kind": kind, "design": design, "cfg_json_sha256": hashlib.sha256(cfg.to_json().encode()).hexdigest(),
            "n": len(seeds), "seed_commitment": hashlib.sha256(json.dumps([int(s) for s in seeds]).encode()).hexdigest(),
            "l2_source_hash": l2_source_hash(), "generator_source_hash": generator_source_hash()}


def build_worlds(cfg, seeds, work: Path, workers: int, head: dict, files=(), development: bool = False,
                 log=print, max_tries: int = MAX_TRIES, policy: dict | None = None) -> dict:
    """Admit one L2 world per requested seed into work/worlds/, skipping complete worlds. A walk that exhausts
    max_tries is recorded as worlds/<index>.failed.json (counts of rejections) and the build goes on; it is retried
    on the next run. Returns counts."""
    work.mkdir(parents=True, exist_ok=True)
    wdir = work / "worlds"
    wdir.mkdir(exist_ok=True)
    hf = work / "build.json"
    if hf.exists():
        old = json.loads(hf.read_text())
        diff = sorted(k for k in head if old.get(k) != head[k])
        if diff:
            raise BuildError(f"resume refused: {diff} differ from the recorded build header")
    else:
        _atomic_bytes(hf, json.dumps(head, indent=1).encode())
    todo = [i for i in range(len(seeds)) if not _world_ok(wdir, i)]
    done0 = len(seeds) - len(todo)
    policy = policy or {"held_out": None, "require_shuffle": True}
    jobs = [(i, cfg.to_json(), int(seeds[i]), development, tuple(files), int(max_tries), policy["held_out"],
             policy["require_shuffle"]) for i in todo]
    failed = []

    def keep(k, res):
        i, params, state0, summary, programs = res
        if params is None:
            failed.append(i)
            _atomic_bytes(wdir / f"{i:05d}.failed.json", json.dumps(summary).encode())
            log(f"world {i}: walk exhausted ({max_tries} tries); recorded, retried on the next run")
            return
        (wdir / f"{i:05d}.failed.json").unlink(missing_ok=True)
        _write_world(wdir, i, params, state0, summary, programs)
        log(f"{done0 + k + 1 - len(failed)}/{len(seeds)} worlds ({summary['cpu_seconds']:.0f} CPU s)")
    if jobs:
        if workers > 1 and len(jobs) > 1:
            with mp.get_context("spawn").Pool(min(workers, len(jobs))) as p:
                for k, res in enumerate(p.imap_unordered(_job, jobs)):
                    keep(k, res)
        else:
            for k, j in enumerate(jobs):
                keep(k, _job(j))
    return {"worlds": len(seeds), "resumed": done0, "built": len(todo) - len(failed), "failed": sorted(failed)}


def assemble(cfg, seeds, work: Path):
    """(WorldPool, records) from work/worlds/ (every world must be complete)."""
    from crucible6 import schema
    from crucible6.env.pool import WorldPool
    wdir = work / "worlds"
    ps, ss, sums, progs = [], [], [], []
    for i in range(len(seeds)):
        if not _world_ok(wdir, i):
            raise BuildError(f"world {i} incomplete")
        z = np.load(wdir / f"{i:05d}.npz")
        p = {k[2:]: z[k] for k in z.files if k.startswith("p/")}
        s = {k[2:]: z[k] for k in z.files if k.startswith("s/")}
        R, S = p["rx_reactants"].shape[0], p["src_species"].shape[0]
        ps.append({n: p[n] for n, _, _ in schema.param_fields(cfg, R, S)})
        ss.append({n: s[n] for n, _, _ in schema.state_fields(cfg)})
        progs.append([z[k] for k in sorted((k for k in z.files if k.startswith("alt/")), key=lambda k: int(k[4:]))])
        sums.append(json.loads((wdir / f"{i:05d}.json").read_text())["summary"])
        if int(sums[-1]["seed_requested"]) != int(seeds[i]):
            raise BuildError(f"world {i} was built for another seed")
    pool = WorldPool(cfg, [int(s) for s in seeds], ps, ss, sums)
    return pool, {"targets": [int(x["target"]) for x in sums], "programs": progs, "summaries": sums}


def _commit() -> str:
    return subprocess.run(["git", "-C", str(Path(__file__).resolve().parents[1]), "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()


def _sums(d: Path) -> None:
    """SHA256SUMS over every regular file of d (worlds/ excluded), written LAST."""
    lines = [f"{_sha(f)}  {f.name}" for f in sorted(d.iterdir()) if f.is_file() and f.name != "SHA256SUMS"]
    _atomic_bytes(d / "SHA256SUMS", ("\n".join(lines) + "\n").encode())


def _save(d: Path, name: str, pool, rec, extra: dict) -> dict:
    from crucible6.gen.l2.pools import save
    man = save(d, name, pool, rec)
    man.update(extra)
    man["admission"] = {"tries": sum(int(s["tries"]) for s in rec["summaries"]),
                        "cpu_seconds": sum(float(s["cpu_seconds"]) for s in rec["summaries"]),
                        "nondegenerate_l2_reading": sum(bool(s["nondegenerate_l2_reading"]) for s in rec["summaries"])}
    (d / f"{name}.json").write_text(json.dumps(man, indent=1, default=int))
    return man


# ---------------------------------------------------------------- commands
def train(out, experiment: str | None = None, sealed_root=None, n: int = 256, workers: int = 8,
          design: str = "novel-param", public: bool = False, tag: str = TRAIN_TAG, seeds=None, log=print,
          max_tries: int = MAX_TRIES) -> dict:
    """The training pool and the shuffled-mechanism pool built from its stored candidates. ``seeds`` overrides the
    public training seeds (tests only; recorded)."""
    from crucible6.gen.l2 import dev_seeds_l2, shuffled_pool
    out = Path(out)
    cfgs = split_configs(design, public, experiment)
    files = salt_files(design, public, experiment, sealed_root)
    cfg = cfgs["train"]
    override = seeds is not None
    seeds = [int(s) for s in (seeds if override else dev_seeds_l2(FAMILY, n, tag))]
    if any(s >= 2 ** 31 for s in seeds):
        raise BuildError("training seeds must have the top bit clear (sealed seeds have it set)")
    pol = shuffle_policy(cfgs, "train")
    head = header(cfg, seeds, design, "train") | {"public_salts": public, "seeds_override": override,
                                                   "experiment": experiment, "shuffle_policy": pol}
    counts = build_worlds(cfg, seeds, out / "train", workers, head, files, log=log, max_tries=max_tries, policy=pol)
    if counts["failed"]:
        raise BuildError(f"{len(counts['failed'])} walks exhausted; rerun (resumes) or raise max_tries")
    pool, rec = assemble(cfg, seeds, out / "train")
    extra = {"design": design, "public_salts": public, "experiment": experiment, "seed_tag": tag,
             "code_commit": _commit(), "shuffle_policy": pol,
             "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")}
    man = _save(out, "train", pool, rec, extra)
    shuf = shuffled_pool(pool, rec["targets"], rec["programs"])
    smeta = {"entries": len(shuf), "base_worlds": len(pool), "programs_per_world": len(shuf) // max(1, len(pool)),
             "entries_index": [[int(s["base_index"]), int(s["variant"])] for s in shuf.summaries]}
    np.savez_compressed(out / "shuffled.npz", **{f"p{i}/rx_cond": np.asarray(p["rx_cond"])
                                                for i, p in enumerate(shuf.params)})
    (out / "shuffled.json").write_text(json.dumps(smeta | {"built_from": "train.npz (states and every other param "
                                                                     "of base_index)"}, indent=1))
    _sums(out)
    return counts | {"admission": man["admission"], "shuffled_entries": len(shuf)}


def dev(out, which: str, n: int = 16, workers: int = 8, design: str = "novel-param", public: bool = True,
        experiment: str | None = None, sealed_root=None, log=print, max_tries: int = MAX_TRIES) -> dict:
    """Development measurement on a split configuration ("train", "SAME" or "NOVEL-PARAM" of ``design``) under its
    D6-78 rule: n worlds from development seeds (dev_seeds_l2 tag "l2-split-dev/v1/<design>/<which>"), the same
    resumable build, a manifest, summary.json and SHA256SUMS last in out/<design>-<which>/."""
    from crucible6.gen.l2 import dev_seeds_l2
    cfgs = split_configs(design, public, experiment)
    cfg = cfgs[which]
    if cfg is None:
        raise BuildError(f"design {design!r} has no {which} configuration")
    files = salt_files(design, public, experiment, sealed_root)
    d = Path(out) / f"{design}-{which}"
    seeds = dev_seeds_l2(FAMILY, n, f"l2-split-dev/v1/{design}/{which}")
    pol = shuffle_policy(cfgs, which)
    head = header(cfg, seeds, design, f"dev-{which}") | {"public_salts": public, "shuffle_policy": pol}
    counts = build_worlds(cfg, seeds, d / "build", workers, head, files, log=log, max_tries=max_tries, policy=pol)
    if counts["failed"]:
        raise BuildError(f"{len(counts['failed'])} walks exhausted (see build/worlds/*.failed.json)")
    pool, rec = assemble(cfg, seeds, d / "build")
    man = _save(d, "pool", pool, rec, {"design": design, "which": which, "public_salts": public,
                                       "code_commit": _commit(), "shuffle_policy": pol})
    sm = rec["summaries"]
    cpu = np.array([float(x["cpu_seconds"]) for x in sm])
    tries = sum(int(x["tries"]) for x in sm)
    rej: dict = {}
    for x in sm:
        for k, v in x["rejection_counts"].items():
            rej[k] = rej.get(k, 0) + int(v)
    summary = {"design": design, "which": which, "worlds": len(sm), "seeds_tried": tries,
               "admission_rate": len(sm) / tries, "cpu_seconds_per_admitted_world": {
                   "mean": float(cpu.mean()), "median": float(np.median(cpu)), "max": float(cpu.max())},
               "rejections_by_first_reason": dict(sorted(rej.items(), key=lambda kv: -kv[1])),
               "nondegenerate_l2_reading": man["admission"]["nondegenerate_l2_reading"],
               "mech_split": json.loads(cfg.to_json())["m4"]["mech_split"], "shuffle_policy": pol,
               "candidates_in_training_parts": [sum(bool(c["in_training_parts"]) for c in x["shuffle"].get(
                   "candidates", [])) for x in sm]}
    (d / "summary.json").write_text(json.dumps(summary, indent=1))
    _sums(d)
    return counts | summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("train", "dev"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--experiment", default=None, help="the sealing authority's experiment id (split salts)")
    ap.add_argument("--sealed-root", default=None, help="evalx.l2.sealed root (default its SEALED_ROOT)")
    ap.add_argument("--which", default="train", choices=("train", "SAME", "NOVEL-PARAM"))
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--design", default="novel-param", choices=DESIGNS)
    ap.add_argument("--public-salts", action="store_true", help="published salts (development measurements only)")
    ap.add_argument("--tag", default=TRAIN_TAG)
    ap.add_argument("--max-tries", type=int, default=MAX_TRIES)
    a = ap.parse_args()
    if a.action == "train":
        r = train(a.out, a.experiment, a.sealed_root, a.n or 256, a.workers, a.design, a.public_salts, a.tag,
                  max_tries=a.max_tries)
    else:
        r = dev(a.out, a.which, a.n or 16, a.workers, a.design, a.public_salts, a.experiment, a.sealed_root,
                max_tries=a.max_tries)
    print(json.dumps(r))


if __name__ == "__main__":
    sys.exit(main())
