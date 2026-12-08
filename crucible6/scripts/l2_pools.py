#!/usr/bin/env python
"""L2 pools at registration time (WS-CD; D6-72, D6-76): the M4-thermal-L2 training pool and its shuffled-mechanism
pool, and the sealed SAME and NOVEL-PARAM evaluation pools. NOT run at full size by CD; a registration runs it.

    # evaluator, once: fresh MechSplit salts in a 0700 sealed root (split_salts.json, 0600; never printed)
    python crucible6/scripts/l2_pools.py salts --sealed-root ROOT
    # training pool (public seeds) + shuffled pool from the stored candidates
    python crucible6/scripts/l2_pools.py train --out DIR --sealed-root ROOT [--n 1024] [--workers 16]
    # sealed evaluation pools (evaluator role): fresh seed salt per set, seeds derived from it
    python crucible6/scripts/l2_pools.py seal --sealed-root ROOT --which SAME --train-dir DIR [--n 128]
    python crucible6/scripts/l2_pools.py seal --sealed-root ROOT --which NOVEL-PARAM --train-dir DIR [--n 128]
    # development measurement of a split configuration (public salts, development seeds)
    python crucible6/scripts/l2_pools.py dev --out DIR --which NOVEL-PARAM --public-salts [--n 12]

Split design (contract v4 4.2; ``--design``):
* ``novel-param`` (default): MechSplit salts s1, s2 = "l2:s1", "l2:s2" (sealed). Training = the NOVEL-PARAM TRAIN
  configuration (shape part A under s1, exact part A under s2). Sealed SAME = that same configuration with sealed
  seeds (new seeds of the training family and parts). Sealed NOVEL-PARAM = the NOVEL-PARAM TEST configuration (shape
  part A, exact part B: same skeletons and shapes, constants and thresholds redrawn). Shuffle readiness (D6-78):
  required for training and SAME, with candidates rejected only if they lie in the held-out NOVEL-PARAM test region
  (the parts each kept candidate met are recorded per world); NOT required for sealed NOVEL-PARAM.
* ``same``: training and sealed SAME = split_pair(cfg, "SAME") (skeleton part A under s1); no NOVEL-PARAM set.
* ``none``: no MechSplit (development and tests only).
``--public-salts`` uses the published "public:" salt ids (development measurements only; no sealed root needed for
salts).

Resumable: every world is written as worlds/<index>.npz + worlds/<index>.json (atomic replace; the JSON carries the
npz sha256) as soon as it is admitted; a rerun with the same arguments skips every complete world and refuses if the
configuration, seeds or gen/l2 source differ from the recorded build header (build.json). Outputs are assembled when
every world exists: the pool (npz + manifest with every world's admission reasons, l2_source_hash,
generator_source_hash, the design and the code commit), for training also the shuffled pool, and SHA256SUMS LAST.
Sealed sets live in ROOT/<which>/ (0700; files 0600 via umask 077): a fresh 256-bit seed salt minted once, seeds
derived from it (top bit set, so disjoint from the public training seeds, which have it clear; checked), a receipt
with the seed commitment and content hashes. A completed sealed set is never re-minted. Only counts are printed.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import multiprocessing as mp
import os
import secrets
import subprocess
import sys
from pathlib import Path

import numpy as np

FAMILY = "M4-thermal-L2"
SALT_IDS = ("l2:s1", "l2:s2")
PUBLIC_SALT_IDS = ("public:l2:s1", "public:l2:s2")
SPLIT_SALTS_FILE = "split_salts.json"
TRAIN_TAG = "l2-train/v1"
DESIGNS = ("novel-param", "same", "none")


class BuildError(RuntimeError):
    pass


# ---------------------------------------------------------------- configurations and salts
def split_configs(design: str = "novel-param", public: bool = False, family: str = FAMILY) -> dict:
    """{"train": cfg, "SAME": cfg, "NOVEL-PARAM": cfg or None} for a split design (see the module docstring)."""
    from crucible6.gen import mechsplit
    from crucible6.gen.l2 import family_config_l2
    base = family_config_l2(family)
    ids = PUBLIC_SALT_IDS if public else SALT_IDS
    if design == "novel-param":
        tr, te = mechsplit.split_pair(base, "NOVEL-PARAM", ids)
        return {"train": tr, "SAME": tr, "NOVEL-PARAM": te}
    if design == "same":
        tr, te = mechsplit.split_pair(base, "SAME", ids)
        return {"train": tr, "SAME": te, "NOVEL-PARAM": None}
    if design == "none":
        return {"train": base, "SAME": base, "NOVEL-PARAM": None}
    raise BuildError(f"design must be one of {DESIGNS}")


def shuffle_policy(design: str, which: str, public: bool = False) -> dict:
    """D6-78: the shuffle-readiness rule of a pool. Design "novel-param": training and sealed SAME require readiness
    with candidates checked only against the held-out NOVEL-PARAM test region; sealed NOVEL-PARAM does not require
    readiness (never served shuffled). Other designs: readiness required, candidates meet the configuration's split
    (the D6-72 rule)."""
    import dataclasses as _dc
    if design == "novel-param":
        held = [_dc.asdict(sp) for sp in split_configs(design, public)["NOVEL-PARAM"].m4.mech_split]
        if which == "NOVEL-PARAM":
            return {"held_out": None, "require_shuffle": False}
        return {"held_out": held, "require_shuffle": True}
    return {"held_out": None, "require_shuffle": True}


def make_salts(sealed_root) -> list[str]:
    """Evaluator: write fresh MechSplit salts for SALT_IDS to ROOT/split_salts.json (0600, root 0700). Refuses to
    overwrite. Returns the ids (never the salts)."""
    root = Path(sealed_root)
    old = os.umask(0o077)
    try:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(root, 0o700)
        f = root / SPLIT_SALTS_FILE
        if f.exists():
            raise BuildError(f"{f} exists (salts are minted once)")
        data = json.dumps({i: secrets.token_hex(32) for i in SALT_IDS}).encode()
        fd = os.open(f, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            os.write(fd, data)
        finally:
            os.close(fd)
        return list(SALT_IDS)
    finally:
        os.umask(old)


def salt_files(sealed_root, design: str, public: bool) -> list[str]:
    """The salt store(s) workers must load (none for public salts or design "none")."""
    if public or design == "none":
        return []
    f = Path(sealed_root) / SPLIT_SALTS_FILE
    if not f.is_file():
        raise BuildError(f"{f} missing: run `salts` first (evaluator)")
    from crucible6.gen import mechsplit
    mechsplit.load_salts(str(f))                          # this process too (verification, shuffled pool checks)
    return [str(f)]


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
def train(out, sealed_root=None, n: int = 1024, workers: int = 8, design: str = "novel-param",
          public: bool = False, tag: str = TRAIN_TAG, seeds=None, log=print, max_tries: int = MAX_TRIES) -> dict:
    """The training pool and the shuffled-mechanism pool built from its stored candidates. ``seeds`` overrides the
    public training seeds (tests only; recorded)."""
    from crucible6.gen.l2 import dev_seeds_l2, shuffled_pool
    out = Path(out)
    cfgs = split_configs(design, public)
    files = salt_files(sealed_root, design, public)
    cfg = cfgs["train"]
    override = seeds is not None
    seeds = [int(s) for s in (seeds if override else dev_seeds_l2(FAMILY, n, tag))]
    if any(s >= 2 ** 31 for s in seeds):
        raise BuildError("training seeds must have the top bit clear (sealed seeds have it set)")
    pol = shuffle_policy(design, "train", public)
    head = header(cfg, seeds, design, "train") | {"public_salts": public, "seeds_override": override,
                                                   "shuffle_policy": pol}
    counts = build_worlds(cfg, seeds, out / "train", workers, head, files, log=log, max_tries=max_tries, policy=pol)
    if counts["failed"]:
        raise BuildError(f"{len(counts['failed'])} walks exhausted; rerun (resumes) or raise max_tries")
    pool, rec = assemble(cfg, seeds, out / "train")
    extra = {"design": design, "public_salts": public, "seed_tag": tag, "code_commit": _commit(),
             "shuffle_policy": pol, "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")}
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


def seal(sealed_root, which: str, n: int = 128, workers: int = 8, design: str = "novel-param",
         public: bool = False, seeds=None, train_dir=None, log=print, max_tries: int = MAX_TRIES) -> dict:
    """A sealed evaluation pool (evaluator role) in ROOT/<which>/. ``train_dir``: the training pool's output
    directory, whose requested and used seeds the sealed set must avoid (in addition to the public training seed
    stream). ``seeds`` overrides the salt-derived seeds (tests only; the receipt records test_config)."""
    from crucible6.evalx import l1a2_sealed as S
    from crucible6.gen.l2 import dev_seeds_l2
    if which not in ("SAME", "NOVEL-PARAM"):
        raise BuildError("which must be SAME or NOVEL-PARAM")
    if S.salt_env_vars():
        raise BuildError(f"refusing to seal: salt-like environment variables present {S.salt_env_vars()}")
    cfgs = split_configs(design, public)
    if cfgs[which] is None:
        raise BuildError(f"design {design!r} has no {which} set")
    files = salt_files(sealed_root, design, public)
    cfg = cfgs[which]
    d = Path(sealed_root) / which.lower()
    old = os.umask(0o077)
    try:
        d.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(d, 0o700)
        if (d / "receipt.json").exists():
            raise BuildError(f"{d} holds a completed sealed set (never re-minted)")
        sf = d / "salt"
        if not sf.exists():
            S._write_private(sf, secrets.token_hex(32).encode())
        salt = sf.read_bytes().decode()
        test = seeds is not None
        seeds = [int(s) for s in (seeds if test else S.derive_seeds(salt, n, f"L2/{FAMILY}/{which}"))]
        if not test and not all(s >= 2 ** 31 for s in seeds):
            raise BuildError("sealed seeds must have the top bit set")
        train_seeds = set(dev_seeds_l2(FAMILY, 4 * 1024, TRAIN_TAG))
        if train_dir is not None:
            tm = json.loads((Path(train_dir) / "train.json").read_text())
            train_seeds |= {int(x) for x in tm["seeds_requested"] + tm["seeds_used"]}
        others = set()
        for sub in Path(sealed_root).iterdir():
            m = sub / f"{sub.name}.json"
            if sub.is_dir() and sub.resolve() != d.resolve() and m.is_file():
                mm = json.loads(m.read_text())
                others |= {int(x) for x in mm.get("seeds_requested", []) + mm.get("seeds_used", [])}
        overlap = {"training_seeds": sum(s in train_seeds for s in seeds), "other_sealed": sum(s in others for s in seeds)}
        if any(overlap.values()):
            raise BuildError(f"sealed seeds overlap (counts only): {overlap}")
        pol = shuffle_policy(design, which, public)
        head = header(cfg, seeds, design, f"sealed-{which}") | {"public_salts": public, "test_config": test,
                                                                  "shuffle_policy": pol}
        counts = build_worlds(cfg, seeds, d / "build", workers, head, files, log=log, max_tries=max_tries,
                              policy=pol)
        if counts["failed"]:
            raise BuildError(f"{len(counts['failed'])} walks exhausted; rerun (resumes) or raise max_tries")
        pool, rec = assemble(cfg, seeds, d / "build")
        used = {int(s["seed_used"]) for s in rec["summaries"]}
        if used & (train_seeds | others):
            raise BuildError("a sealed world's seed_used meets the training or another sealed set")
        extra = {"design": design, "which": which, "public_salts": public, "code_commit": _commit(),
                 "shuffle_policy": pol, "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")}
        man = _save(d, d.name, pool, rec, extra)
        receipt = {"family": FAMILY, "which": which, "design": design, "n_worlds": len(seeds), "test_config": test,
                   "public_salts": public, "sha256_commitment": S.seed_commitment(seeds),
                   "pool_sha256": _sha(d / f"{d.name}.npz"), "pool_manifest_sha256": _sha(d / f"{d.name}.json"),
                   "l2_source_hash": man["l2_source_hash"], "generator_source_hash": man["generator_source_hash"],
                   "admission": man["admission"], "disjoint_from": overlap, "code_commit": extra["code_commit"],
                   "shuffle_policy": pol,
                   "created_at": extra["created_at"],
                   "salt": "fresh secrets.token_hex(32), stored only in this directory (0600)"}
        S._write_private(d / "receipt.json", json.dumps(receipt, indent=1).encode())
        _sums(d)
        return counts | {"which": which, "sha256_commitment": receipt["sha256_commitment"],
                         "admission": man["admission"]}
    finally:
        os.umask(old)


def dev(out, which: str, n: int = 12, workers: int = 8, design: str = "novel-param", public: bool = True,
        sealed_root=None, log=print, max_tries: int = MAX_TRIES) -> dict:
    """Development measurement on a split configuration ("train", "SAME" or "NOVEL-PARAM" of ``design``): n worlds
    from development seeds (dev_seeds_l2 tag "l2-split-dev/v1/<design>/<which>"), the same resumable build, a manifest
    and SHA256SUMS last in out/<design>-<which>/. Admission rate and CPU s per admitted world are in the summary."""
    from crucible6.gen.l2 import dev_seeds_l2
    cfg = split_configs(design, public)[which if which != "train" else "train"]
    if cfg is None:
        raise BuildError(f"design {design!r} has no {which} configuration")
    files = salt_files(sealed_root, design, public)
    d = Path(out) / f"{design}-{which}"
    seeds = dev_seeds_l2(FAMILY, n, f"l2-split-dev/v1/{design}/{which}")
    pol = shuffle_policy(design, which, public)
    head = header(cfg, seeds, design, f"dev-{which}") | {"public_salts": public, "shuffle_policy": pol}
    counts = build_worlds(cfg, seeds, d / "build", workers, head, files, log=log, max_tries=max_tries, policy=pol)
    if counts["failed"]:
        raise BuildError(f"{len(counts['failed'])} walks exhausted (see build/worlds/*.failed.json)")
    pool, rec = assemble(cfg, seeds, d / "build")
    man = _save(d, "pool", pool, rec, {"design": design, "which": which, "public_salts": public,
                                       "code_commit": _commit()})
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
    ap.add_argument("action", choices=("salts", "train", "seal", "dev"))
    ap.add_argument("--sealed-root", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--which", default=None, choices=("SAME", "NOVEL-PARAM", "train"))
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--design", default="novel-param", choices=DESIGNS)
    ap.add_argument("--public-salts", action="store_true", help="published salts (development measurements only)")
    ap.add_argument("--tag", default=TRAIN_TAG)
    ap.add_argument("--max-tries", type=int, default=MAX_TRIES)
    ap.add_argument("--train-dir", default=None, help="seal: the training pool directory (its seeds are avoided)")
    a = ap.parse_args()
    if a.action == "salts":
        print(json.dumps({"salt_ids": make_salts(a.sealed_root)}))
    elif a.action == "train":
        r = train(a.out, a.sealed_root, a.n or 1024, a.workers, a.design, a.public_salts, a.tag,
                  max_tries=a.max_tries)
        print(json.dumps(r))
    elif a.action == "seal":
        r = seal(a.sealed_root, a.which, a.n or 128, a.workers, a.design, a.public_salts, train_dir=a.train_dir,
                 max_tries=a.max_tries)
        print(json.dumps(r))
    else:
        r = dev(a.out, a.which, a.n or 12, a.workers, a.design, a.public_salts, a.sealed_root,
                max_tries=a.max_tries)
        print(json.dumps(r))


if __name__ == "__main__":
    sys.exit(main())
