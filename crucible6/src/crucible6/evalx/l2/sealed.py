"""EVALUATOR-SIDE sealed L2 evaluation pools, SAME and NOVEL-PARAM (contract v4 4.2 / 7.1 / 7.2; D6-13 / D6-29 salts;
the L1-A2 / L1-C / L4-T sealing pattern), generic over any M4 family configuration.

Two kinds of secret live in the experiment's private directory ``<root>/<experiment>/`` (mode 0700, files 0600;
default root /root/.crucible6_sealed/l2). Nothing here is ever printed: reports carry counts and commitments only.

1. SPLIT SALTS (`init_splits`, BEFORE any training pool is built). The mechanism partition of contract 4.2: two salts,
   ids ``l2:<experiment>:shape`` and ``l2:<experiment>:exact`` (gen.mechsplit; never "public:"). `split_configs`:
       train        = family cfg with MechSplit(shape salt, A, "shape") and MechSplit(exact salt, A, "exact")
       SAME         = train (new seeds of the same family and part)
       NOVEL-PARAM  = shape part A, exact part B (same skeletons and shapes, constants and thresholds redrawn)
   which is gen.mechsplit.split_pair(cfg, "NOVEL-PARAM", ids); SAME uses the NOVEL-PARAM training configuration so
   one training pool serves both test splits. The training-pool builder (world side, never a learner) registers
   them with `register_splits` and builds with `build_pool` (which registers them in its worker processes too).
2. THE SEED SALT (`mint`, AFTER training has ended): a fresh secrets.token_hex(32), minted once per experiment,
   never in an environment variable. Sealed seeds: seed_i = sha256("crucible6/L2/<experiment>/sealed/<split>/<salt>/
   <i>")[:4] little-endian | 2**31 (top bit set: never a development seed), first n distinct per split.

`mint` refuses (nothing written) when a salt-like environment variable is set, a training process is alive, the
split salts are missing, the experiment already has a seed salt, a requested seed lacks the top bit, or any sealed
seed (requested or used, any split) meets an excluded set (training pools, development worlds, every other sealed
set under the same root) or the other split; every sealed world is checked against its split's constraints
(gen.mechsplit.violations). Worlds are admitted with gen.generate_admitted (identifiability gate of the family on);
``generator`` names the admitted-world generator as "module:function" returning (params, state0, report, seed_used)
(default gen.generate_admitted; the L2 variant: "crucible6.gen.l2:generate_admitted_l2"); it and a hash of its
package's sources are recorded and used again by `load_verified`. ``admit=False`` (tests only) uses gen.generate +
gen.initial_state with the same seed walk on split violations only, and is recorded. `load_verified` re-checks
permissions, salt -> seeds -> commitments (and registered commitments), content hashes, generator source, configs,
split-salt commitments, and regenerates spot-checked worlds field by field.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import io
import json
import multiprocessing as mp
import os
import re
import secrets
import stat
from pathlib import Path

import numpy as np

SEALED_ROOT = "/root/.crucible6_sealed/l2"
SPLITS = ("SAME", "NOVEL-PARAM")
SPLIT_SALTS_FILE, SPLITS_RECEIPT = "split_salts.json", "splits.json"
SALT_FILE, MANIFEST_FILE, RECEIPT_FILE = "salt", "pool.json", "receipt.json"
TRAINING_PATTERNS = ("l1_run.py", "l4_target.py", "l2_train", "m3_pilot", "train_l2")
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,80}$")


class SealError(RuntimeError):
    pass


def pool_file(split: str) -> str:
    return f"pool_{split}.npz"


def experiment_dir(experiment: str, root=SEALED_ROOT) -> Path:
    if not _NAME.match(str(experiment)):
        raise SealError("experiment ids are [A-Za-z0-9._-], starting with a letter or digit")
    return Path(root) / str(experiment)


def split_salt_ids(experiment: str) -> tuple[str, str]:
    return f"l2:{experiment}:shape", f"l2:{experiment}:exact"


def split_configs(family_cfg, experiment: str) -> dict:
    from ...gen import mechsplit
    train, novel = mechsplit.split_pair(family_cfg, "NOVEL-PARAM", split_salt_ids(experiment))
    return {"train": train, "SAME": train, "NOVEL-PARAM": novel}


def _write_private(path: Path, data: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        view = memoryview(data)
        while view:
            view = view[os.write(fd, view):]
        os.fsync(fd)
    finally:
        os.close(fd)
    os.chmod(path, 0o600)


def _private_dir(d: Path) -> None:
    old = os.umask(0o077)
    try:
        d.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(d, 0o700)
    finally:
        os.umask(old)


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# ------------------------------------------------------------------------------------------------ split salts
def init_splits(experiment: str, root=SEALED_ROOT) -> dict:
    """Mint the two split salts (once, before any training pool). Returns the public receipt."""
    d = experiment_dir(experiment, root)
    _private_dir(d)
    if (d / SPLIT_SALTS_FILE).exists():
        raise SealError("this experiment already has split salts (minted once)")
    ids = split_salt_ids(experiment)
    salts = {i: secrets.token_hex(32) for i in ids}
    receipt = {"experiment": experiment, "salt_ids": list(ids), "created_at": _now(),
               "salt_commitments": {i: _sha(bytes.fromhex(h)) for i, h in salts.items()},
               "splits": {"train": "shape A + exact A", "SAME": "= train (new seeds)",
                          "NOVEL-PARAM": "shape A + exact B"}}
    _write_private(d / SPLIT_SALTS_FILE, json.dumps(salts).encode())
    _write_private(d / SPLITS_RECEIPT, json.dumps(receipt, indent=1).encode())
    return receipt


def _split_salts(d: Path) -> dict:
    f = d / SPLIT_SALTS_FILE
    if not f.exists():
        raise SealError("no split salts: init_splits runs before the training pool is built")
    return json.loads(f.read_bytes())


def register_splits(experiment: str, root=SEALED_ROOT) -> list:
    """Register the experiment's split salts in this process (world side only). Returns the salt ids."""
    from ...gen import mechsplit
    salts = _split_salts(experiment_dir(experiment, root))
    for k, v in salts.items():
        mechsplit.register_salt(k, bytes.fromhex(v))
    return sorted(salts)


# ------------------------------------------------------------------------------------------------ pools
def _init_worker(salts_hex: dict) -> None:
    from ...gen import mechsplit
    for k, v in salts_hex.items():
        mechsplit.register_salt(k, bytes.fromhex(v))


def _generator(spec: str):
    import importlib
    mod, _, fn = str(spec).rpartition(":")
    if not mod or not fn:
        raise SealError("a generator is named 'module:function'")
    return getattr(importlib.import_module(mod), fn)


def generator_hash(spec: str | None) -> str | None:
    """sha256 over the .py sources (name + bytes, sorted) of the generator function's package directory."""
    if spec is None:
        return None
    import inspect
    d = Path(inspect.getsourcefile(_generator(spec))).resolve().parent
    h = hashlib.sha256()
    for f in sorted(d.glob("*.py")):
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def _build_one(args):
    cfg_json, seed, admit, generator = args
    if admit and generator:
        from ...env.pool import _cfg_from_json
        params, state0, rep, used = _generator(generator)(_cfg_from_json(cfg_json), int(seed))
        return params, state0, {"seed_requested": int(seed), "seed_used": int(used),
                                "tries": int(rep.get("tries", 1)) if isinstance(rep, dict) else 1,
                                "n_reactions": int(params["rx_reactants"].shape[0])}
    if admit:
        from ...env.pool import _build_one as b
        return b((cfg_json, seed))
    from ... import gen
    from ...env.pool import _cfg_from_json
    from ...gen import mechsplit
    from ...gen.admission import seed_walk
    cfg = _cfg_from_json(cfg_json)
    rejections = []
    for i in range(64):                       # the generate_admitted seed walk, on split violations only
        s = seed_walk(int(seed), i)
        p = gen.generate(cfg, s)
        if not mechsplit.violations(cfg, p):
            return p, gen.initial_state(cfg, p, s), {"seed_requested": int(seed), "seed_used": int(s),
                                                     "tries": i + 1, "rejections": rejections, "admitted": False}
        rejections.append({"seed": int(s), "reasons": ["mech_split"]})
    raise RuntimeError("no world in the split's parts within 64 seeds")


def build_pool(cfg, seeds, salts_hex: dict, workers: int = 8, admit: bool = True, generator: str | None = None):
    """A WorldPool of `seeds` under `cfg`, the split salts registered in every generating process (never cached)."""
    from ...env.pool import WorldPool
    seeds = [int(s) for s in seeds]
    jobs = [(cfg.to_json(), s, bool(admit), generator) for s in seeds]
    _init_worker(salts_hex)
    if workers > 1 and len(seeds) > 1:
        with mp.get_context("spawn").Pool(min(workers, len(seeds)), initializer=_init_worker,
                                          initargs=(salts_hex,)) as pool:
            out = pool.map(_build_one, jobs, chunksize=1)
    else:
        out = [_build_one(j) for j in jobs]
    return WorldPool(cfg, seeds, [o[0] for o in out], [o[1] for o in out], [o[2] for o in out])


def _pool_bytes(pool) -> bytes:
    arrays = {}
    for i, (p, s) in enumerate(zip(pool.params, pool.states)):
        arrays.update({f"p{i}/{k}": np.asarray(v) for k, v in p.items()})
        arrays.update({f"s{i}/{k}": np.asarray(v) for k, v in s.items()})
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


def _pool_from_bytes(cfg, data: bytes, seeds, summaries):
    from ...env.pool import WorldPool
    z = np.load(io.BytesIO(data), allow_pickle=False)
    params, states = [], []
    for i in range(len(seeds)):
        params.append({k.split("/", 1)[1]: z[k] for k in z.files if k.startswith(f"p{i}/")})
        states.append({k.split("/", 1)[1]: z[k] for k in z.files if k.startswith(f"s{i}/")})
    return WorldPool(cfg, list(seeds), params, states, list(summaries))


def derive_seeds(salt: str, n: int, experiment: str, split: str) -> list[int]:
    out, seen, i = [], set(), 0
    while len(out) < n:
        h = hashlib.sha256(f"crucible6/L2/{experiment}/sealed/{split}/{salt}/{i}".encode()).digest()
        s = int.from_bytes(h[:4], "little") | 0x80000000
        if s not in seen:
            seen.add(s)
            out.append(s)
        i += 1
    return out


def seed_commitment(seeds) -> str:
    return _sha(json.dumps([int(s) for s in seeds]).encode())


def other_sealed_sets(root, experiment: str) -> dict:
    """Seeds of every other sealed set under the root (L2 pool.json files, and L1-style pool.json one level up)."""
    out = {}
    r = Path(root)
    for base in (r, r.parent):
        if not base.is_dir():
            continue
        for sub in sorted(base.iterdir()):
            f = sub / MANIFEST_FILE
            if not sub.is_dir() or sub.resolve() == experiment_dir(experiment, root).resolve() or not f.is_file():
                continue
            try:
                man = json.loads(f.read_bytes())
            except (OSError, ValueError):
                continue
            vals = []
            for k in ("seeds_requested", "seeds_used"):
                v = man.get(k, [])
                vals += [x for xs in v.values() for x in xs] if isinstance(v, dict) else list(v)
            out[f"sealed:{sub.name}"] = {int(s) for s in vals}
    return out


def mint(experiment: str, family_cfg, n_per_split: dict, exclude: dict | None = None, root=SEALED_ROOT,
         workers: int = 8, code_commit: str = "unknown", admit: bool = True, allow_concurrent_training: bool = False,
         training_patterns=TRAINING_PATTERNS, generator: str | None = None, log=None) -> dict:
    """Mint the experiment's sealed SAME / NOVEL-PARAM pools (once, after training). ``exclude``: {name: seeds (an
    iterable, or a range / set kept as is)} the sealed seeds (requested and used) must not meet. Returns the public
    receipt."""
    from ...env.pool import generator_source_hash
    from ...gen import mechsplit
    from .. import l1a2_sealed as S1
    d = experiment_dir(experiment, root)
    if S1.salt_env_vars():
        raise SealError("refusing to seal: salt-like environment variables are present")
    live = S1.running_training_processes(tuple(training_patterns))
    if live and not allow_concurrent_training:
        raise SealError(f"refusing to seal while {len(live)} training process(es) are alive")
    splits = [s for s in SPLITS if int(n_per_split.get(s, 0)) > 0]
    if not splits:
        raise SealError("nothing to mint")
    salts_hex = _split_salts(d)
    if any((d / f).exists() for f in (SALT_FILE, MANIFEST_FILE, RECEIPT_FILE)):
        raise SealError("this experiment already holds a sealed set (never re-minted, never reused)")
    cfgs = split_configs(family_cfg, experiment)
    salt = secrets.token_hex(32)
    seeds = {sp: derive_seeds(salt, int(n_per_split[sp]), experiment, sp) for sp in splits}
    if not all(s >= 2 ** 31 for sp in splits for s in seeds[sp]):
        raise SealError("sealed requested seeds must have the top bit set")
    pools = {}
    for sp in splits:
        pools[sp] = build_pool(cfgs[sp], seeds[sp], salts_hex, workers, admit, generator)
        if log:
            log(f"{sp}: {len(pools[sp])} worlds built")
    _init_worker(salts_hex)
    viol = {sp: sum(len(mechsplit.violations(cfgs[sp], p)) for p in pools[sp].params) for sp in splits}
    if any(viol.values()):
        raise SealError(f"sealed worlds outside their split's parts (counts): {viol}; nothing written")
    mine = {sp: set(seeds[sp]) | {int(s) for s in pools[sp].seeds_used} for sp in splits}
    excl = {name: (other if isinstance(other, (range, set, frozenset)) else {int(s) for s in other})
            for name, other in (exclude or {}).items()}
    excl.update(other_sealed_sets(root, experiment))
    overlaps = {f"{sp}~{name}": sum(1 for s in mine[sp] if s in other)
                for sp in splits for name, other in excl.items()}
    if len(splits) == 2:
        overlaps["SAME~NOVEL-PARAM"] = len(mine["SAME"] & mine["NOVEL-PARAM"])
    if any(overlaps.values()):
        raise SealError(f"sealed seeds overlap excluded sets (counts only): "
                        f"{ {k: v for k, v in overlaps.items() if v} }; nothing written")
    data = {sp: _pool_bytes(pools[sp]) for sp in splits}
    manifest = {"experiment": experiment, "splits": splits, "admit": bool(admit), "generator": generator,
                "generator_package_hash": generator_hash(generator),
                "cfg": {sp: json.loads(cfgs[sp].to_json()) for sp in splits},
                "seeds_requested": {sp: seeds[sp] for sp in splits},
                "seeds_used": {sp: [int(s) for s in pools[sp].seeds_used] for sp in splits},
                "summaries": {sp: pools[sp].summaries for sp in splits},
                "generator_source_hash": generator_source_hash()}
    mbytes = json.dumps(manifest, indent=1).encode()
    split_receipt = json.loads((d / SPLITS_RECEIPT).read_bytes())
    receipt = {"experiment": experiment, "splits": splits, "n_worlds": {sp: len(seeds[sp]) for sp in splits},
               "sha256_commitment": {sp: seed_commitment(seeds[sp]) for sp in splits},
               "pool_sha256": {sp: _sha(data[sp]) for sp in splits}, "pool_manifest_sha256": _sha(mbytes),
               "generator_source_hash": manifest["generator_source_hash"], "admit": bool(admit),
               "generator": generator, "generator_package_hash": manifest["generator_package_hash"],
               "split_salt_commitments": split_receipt["salt_commitments"],
               "n_seed_walks": {sp: int(sum(1 for a, b in zip(seeds[sp], pools[sp].seeds_used) if a != b))
                                for sp in splits},
               "disjoint_from": {name: {"n_seeds": len(other), "overlap": 0} for name, other in excl.items()},
               "created_at": _now(), "code_commit": code_commit, "concurrent_training_processes": len(live),
               "salt": "fresh secrets.token_hex(32), stored only in the experiment's sealed directory (0600), never "
                       "in an environment variable; minted after training",
               "isolation": "procedural: all processes run as root on this host; the jailed evaluator role "
                            "(iso.evaluator, separate uid) is not used by this minting"}
    old = os.umask(0o077)
    try:
        _write_private(d / SALT_FILE, salt.encode())
        for sp in splits:
            _write_private(d / pool_file(sp), data[sp])
        _write_private(d / MANIFEST_FILE, mbytes)
        _write_private(d / RECEIPT_FILE, json.dumps(receipt, indent=1).encode())
    finally:
        os.umask(old)
    return receipt


def permissions_report(experiment: str, root=SEALED_ROOT) -> dict:
    d = experiment_dir(experiment, root)
    files = {f.name: oct(stat.S_IMODE(f.stat().st_mode)) for f in sorted(d.iterdir()) if f.is_file()}
    ok = stat.S_IMODE(d.stat().st_mode) == 0o700 and all(m == oct(0o600) for m in files.values())
    return {"dir_mode": oct(stat.S_IMODE(d.stat().st_mode)), "files": files, "ok": bool(ok)}


def load_verified(experiment: str, family_cfg, root=SEALED_ROOT, registered_commitments: dict | None = None,
                  spot_check: int = 2, workers: int = 1, log=None):
    """Load and verify the sealed pools (see the module docstring). Returns ({split: WorldPool}, report)."""
    from ...env.pool import generator_source_hash
    d = experiment_dir(experiment, root)
    perms = permissions_report(experiment, root)
    if not perms["ok"]:
        raise SealError(f"sealed directory permissions are not 0700/0600: {perms}")
    salts_hex = _split_salts(d)
    salt = (d / SALT_FILE).read_bytes().decode()
    mbytes = (d / MANIFEST_FILE).read_bytes()
    manifest = json.loads(mbytes)
    receipt = json.loads((d / RECEIPT_FILE).read_bytes())
    split_receipt = json.loads((d / SPLITS_RECEIPT).read_bytes())
    cfgs = split_configs(family_cfg, experiment)
    problems = []
    if {k: _sha(bytes.fromhex(v)) for k, v in salts_hex.items()} != split_receipt["salt_commitments"]:
        problems.append("split salts differ from their commitments")
    if receipt["split_salt_commitments"] != split_receipt["salt_commitments"]:
        problems.append("receipt split-salt commitments differ")
    if _sha(mbytes) != receipt["pool_manifest_sha256"]:
        problems.append("manifest hash differs from the receipt")
    if manifest["generator_source_hash"] != generator_source_hash():
        problems.append("generator source changed since sealing")
    if manifest.get("generator_package_hash") != generator_hash(manifest.get("generator")):
        problems.append("the world generator's package changed since sealing")
    pools, data = {}, {}
    for sp in manifest["splits"]:
        seeds = derive_seeds(salt, int(receipt["n_worlds"][sp]), experiment, sp)
        com = seed_commitment(seeds)
        if seeds != [int(s) for s in manifest["seeds_requested"][sp]]:
            problems.append(f"{sp}: seeds derived from the salt differ from the stored pool's seeds")
        if com != receipt["sha256_commitment"][sp]:
            problems.append(f"{sp}: seed commitment differs from the receipt")
        if registered_commitments is not None and com != registered_commitments.get(sp):
            problems.append(f"{sp}: seed commitment differs from the registered commitment")
        if json.loads(cfgs[sp].to_json()) != manifest["cfg"][sp]:
            problems.append(f"{sp}: configuration differs from the sealed pool's")
        data[sp] = (d / pool_file(sp)).read_bytes()
        if _sha(data[sp]) != receipt["pool_sha256"][sp]:
            problems.append(f"{sp}: pool content hash differs from the receipt")
    if problems:
        raise SealError("; ".join(problems))
    report = {"permissions": perms, "splits": {}}
    for sp in manifest["splits"]:
        pool = _pool_from_bytes(cfgs[sp], data[sp], manifest["seeds_requested"][sp], manifest["summaries"][sp])
        n = len(pool)
        k = n if spot_check < 0 else min(int(spot_check), n)
        com = receipt["sha256_commitment"][sp]
        order = sorted(range(n), key=lambda i: hashlib.sha256(f"{com}/{i}".encode()).digest())[:k]
        if order:
            regen = build_pool(cfgs[sp], [pool.seeds[i] for i in order], salts_hex, workers, manifest["admit"],
                               manifest.get("generator"))
            for j, i in enumerate(order):
                if int(regen.seeds_used[j]) != int(manifest["seeds_used"][sp][i]):
                    raise SealError(f"{sp}: spot check: world {i} admits a different seed")
                for part, a, b in (("params", regen.params[j], pool.params[i]), ("state", regen.states[j],
                                                                                  pool.states[i])):
                    if set(a) != set(b) or any(not np.array_equal(np.asarray(a[f]), np.asarray(b[f])) for f in a):
                        raise SealError(f"{sp}: spot check: world {i} {part} differ from regeneration")
        pools[sp] = pool
        report["splits"][sp] = {"n_worlds": n, "sha256_commitment": com, "spot_checked_worlds": len(order)}
        if log:
            log(f"{sp}: verified, {len(order)} worlds regenerated identically")
    return pools, report
