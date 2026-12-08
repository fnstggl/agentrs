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

`mint` is RESUMABLE (long L2-variant mints; D6-79 (a)): the first call pre-checks every candidate seed and writes the
seed salt and request.json; each candidate is then written atomically (candidates/<split>/<index>.npz + .json, the
record last; an exhausted walk is recorded as such); a later call with the same request continues with the same salt
and refuses a changed request; a completed set (receipt.json, written last) is never re-minted. It refuses (nothing
written) when a salt-like environment variable is set, a training process is alive, the split salts are missing, a
candidate seed lacks the top bit, or a candidate seed meets an excluded set (training pools, development worlds, every
other sealed set under the same root) or the other split; a candidate whose walked seed meets one of them or an
earlier sealed world is skipped and counted; every sealed world is checked against its split's constraints
(gen.mechsplit.violations). Worlds are admitted with gen.generate_admitted (identifiability gate of the family on);
``generator`` names the admitted-world generator as "module:function" returning (params, state0, report, seed_used)
(default gen.generate_admitted; the L2 variant: L2_GENERATOR = gen.l2.generate_admitted_l2). A named generator is
called with ``split="SAME"`` / ``split="NOVEL-PARAM"`` (the sealed split it builds for; gen.l2 applies D6-78's
shuffle-readiness rule per split) and is refused if it does not accept ``split`` while the configuration is split; the
split is recorded in every world's admission record and in the manifest. The generator, its extra kwargs and a hash
of its package's sources are recorded and used again by `load_verified`. ``admit=False``
(tests only) uses gen.generate + gen.initial_state with the same seed walk on split violations only, and is
recorded. `load_verified` re-checks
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
    cfg_json, seed, admit, generator = args[:4]
    gkw = dict(args[4]) if len(args) > 4 and args[4] else {}
    if admit and generator:
        from ...env.pool import _cfg_from_json
        params, state0, rep, used = _generator(generator)(_cfg_from_json(cfg_json), int(seed), **gkw)
        return params, state0, {"seed_requested": int(seed), "seed_used": int(used),
                                "tries": int(rep.get("tries", 1)) if isinstance(rep, dict) else 1,
                                "n_reactions": int(params["rx_reactants"].shape[0]), "split": gkw.get("split")}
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


def _candidate(args):
    """(status, params, state0, summary or reason) of one candidate seed; an exhausted walk (the generator's
    RuntimeError) is a status, not an error."""
    try:
        p, s0, summ = _build_one(args)
    except RuntimeError as e:
        return "exhausted", None, None, str(e)[:300]
    return "admitted", p, s0, summ


def build_pool(cfg, seeds, salts_hex: dict, workers: int = 8, admit: bool = True, generator: str | None = None,
               generator_kwargs: dict | None = None):
    """A WorldPool of `seeds` under `cfg`, the split salts registered in every generating process (never cached)."""
    from ...env.pool import WorldPool
    seeds = [int(s) for s in seeds]
    jobs = [(cfg.to_json(), s, bool(admit), generator, generator_kwargs or {}) for s in seeds]
    _init_worker(salts_hex)
    if workers > 1 and len(seeds) > 1:
        with mp.get_context("spawn").Pool(min(workers, len(seeds)), initializer=_init_worker,
                                          initargs=(salts_hex,)) as pool:
            out = pool.map(_build_one, jobs, chunksize=1)
    else:
        out = [_build_one(j) for j in jobs]
    return WorldPool(cfg, seeds, [o[0] for o in out], [o[1] for o in out], [o[2] for o in out])


def accepts_split(spec: str) -> bool:
    """Whether the named generator accepts a ``split`` keyword argument."""
    import inspect
    sig = inspect.signature(_generator(spec))
    return "split" in sig.parameters or any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values())


def split_kwargs(cfg, sp: str, generator: str | None, extra: dict | None = None) -> dict:
    """The keyword arguments a named generator receives for sealed split `sp`: ``extra`` plus ``split=sp``. Refuses a
    generator without ``split`` for a split configuration (D6-80: gen.l2 needs the split for D6-78's rule) and a
    caller-supplied ``split``."""
    kw = dict(extra or {})
    if generator is None:
        return kw
    if "split" in kw:
        raise SealError("the split is passed by the mint itself; do not supply it in generator_kwargs")
    if accepts_split(generator):
        kw["split"] = sp
    elif getattr(getattr(cfg, "m4", None), "mech_split", ()):
        raise SealError(f"generator {generator} does not accept split= but the {sp} configuration is split")
    return kw


L2_GENERATOR = "crucible6.gen.l2:generate_admitted_l2"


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


REQUEST_FILE, CAND_DIR = "request.json", "candidates"
MAX_CANDIDATES_FACTOR = 8


class MintInterrupted(SealError):
    """Raised by the ``stop_after`` test hook (a simulated interruption); a later mint call resumes."""


def _atomic_private(path: Path, data: bytes) -> None:
    """Write `data` to `path` atomically (a 0600 temporary file in the same directory, fsync, rename)."""
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(6)}.tmp")
    _write_private(tmp, data)
    os.replace(tmp, path)


def _exclude_digest(excl: dict) -> dict:
    out = {}
    for name, other in sorted(excl.items()):
        if isinstance(other, range):
            out[name] = f"range:{other.start}:{other.stop}:{other.step}"
        else:
            out[name] = _sha(json.dumps(sorted(int(x) for x in other)).encode())
    return out


def _world_bytes(params, state) -> bytes:
    buf = io.BytesIO()
    np.savez_compressed(buf, **{f"p/{k}": np.asarray(v) for k, v in params.items()},
                        **{f"s/{k}": np.asarray(v) for k, v in state.items()})
    return buf.getvalue()


def _world_from_bytes(data: bytes):
    z = np.load(io.BytesIO(data), allow_pickle=False)
    return ({k[2:]: z[k] for k in z.files if k.startswith("p/")}, {k[2:]: z[k] for k in z.files if k.startswith("s/")})


def _cand_dir(d: Path, sp: str) -> Path:
    return d / CAND_DIR / sp


def _records(d: Path, sp: str) -> dict:
    cd = _cand_dir(d, sp)
    out = {}
    if cd.is_dir():
        for f in cd.glob("*.json"):
            rec = json.loads(f.read_bytes())
            out[int(rec["index"])] = rec
    return out


def _request(cfgs, splits, n_per_split, admit, generator, generator_kwargs, excl, factor) -> dict:
    from ...env.pool import generator_source_hash
    return {"splits": list(splits), "n_per_split": {sp: int(n_per_split[sp]) for sp in splits},
            "cfg": {sp: json.loads(cfgs[sp].to_json()) for sp in splits}, "admit": bool(admit),
            "generator": generator,
            "generator_kwargs": {sp: split_kwargs(cfgs[sp], sp, generator, (generator_kwargs or {}).get(sp))
                                 for sp in splits},
            "generator_package_hash": generator_hash(generator), "generator_source_hash": generator_source_hash(),
            "exclude": _exclude_digest(excl), "max_candidates_factor": int(factor)}


def _excluded(rec: dict, used: set, excl: dict) -> bool:
    u, r = int(rec["seed_used"]), int(rec["seed_requested"])
    return u in used or any(u in o or r in o for o in excl.values())


def mint(experiment: str, family_cfg, n_per_split: dict, exclude: dict | None = None, root=SEALED_ROOT,
         workers: int = 8, code_commit: str = "unknown", admit: bool = True, allow_concurrent_training: bool = False,
         training_patterns=TRAINING_PATTERNS, generator: str | None = None, generator_kwargs: dict | None = None,
         max_candidates_factor: int = MAX_CANDIDATES_FACTOR, chunk: int | None = None, stop_after: int | None = None,
         log=None) -> dict:
    """Mint (or RESUME minting) the experiment's sealed SAME / NOVEL-PARAM pools after training. Returns the public
    receipt.

    * The first call checks the environment, pre-checks every candidate seed (n x max_candidates_factor per split,
      derived from a fresh salt) against ``exclude`` ({name: iterable, or a range / set kept as is}), the other sealed
      sets under the root and the other split, and only then writes the seed salt and request.json (refusals write
      nothing).
    * Candidates are generated in index order, ``chunk`` at a time (default: workers), with ``generator`` /
      ``generator_kwargs`` ({split: further JSON keyword arguments}; a named generator also gets split=<split>).
      Each finished candidate is written atomically as candidates/<split>/<index>.npz (an admitted world) and
      <index>.json (its record with the split, written last: status admitted with the seeds and the npz sha256, or
      exhausted with the walk's reason).
    * A later call with the SAME request resumes with the same salt and skips every recorded candidate; any changed
      request (splits, n, configurations, admission, generator and its kwargs or package, generator source, the
      exclusion sets, the candidate factor) is refused. A completed mint (receipt.json) is never re-minted.
    * The sealed set of a split is the first n admitted candidates (index order) whose seeds meet no excluded set,
      other sealed set or earlier selected world (later candidates, if any were generated, are not used). Exhausted
      and excluded candidates are counted in the receipt.
    ``stop_after`` (tests): raise MintInterrupted after writing that many new candidate records."""
    from ...gen import mechsplit
    from .. import l1a2_sealed as S1
    d = experiment_dir(experiment, root)
    if S1.salt_env_vars():
        raise SealError("refusing to seal: salt-like environment variables are present")
    live = S1.running_training_processes(tuple(training_patterns))
    if live and not allow_concurrent_training:
        raise SealError(f"refusing to seal while {len(live)} training process(es) are alive")
    splits = [sp for sp in SPLITS if int(n_per_split.get(sp, 0)) > 0]
    if not splits:
        raise SealError("nothing to mint")
    salts_hex = _split_salts(d)
    if (d / RECEIPT_FILE).exists():
        raise SealError("this experiment already holds a completed sealed set (never re-minted, never reused)")
    cfgs = split_configs(family_cfg, experiment)
    excl = {name: (other if isinstance(other, (range, set, frozenset)) else {int(x) for x in other})
            for name, other in (exclude or {}).items()}
    factor = int(max_candidates_factor)
    req = _request(cfgs, splits, n_per_split, admit, generator, generator_kwargs, excl, factor)
    N = {sp: int(n_per_split[sp]) * factor for sp in splits}
    if (d / REQUEST_FILE).exists():
        stored = json.loads((d / REQUEST_FILE).read_bytes())["request"]
        if stored != req:
            diff = sorted(k for k in set(stored) | set(req) if stored.get(k) != req.get(k))
            raise SealError(f"a resumed mint must repeat its original request; changed: {diff}")
        if not (d / SALT_FILE).exists():
            raise SealError("request.json without a salt: the sealed directory is inconsistent")
        salt = (d / SALT_FILE).read_bytes().decode()
        resumed = True
    else:
        if (d / SALT_FILE).exists():
            raise SealError("a salt without request.json: the sealed directory is inconsistent")
        salt = secrets.token_hex(32)
        cands = {sp: derive_seeds(salt, N[sp], experiment, sp) for sp in splits}
        if not all(x >= 2 ** 31 for sp in splits for x in cands[sp]):
            raise SealError("sealed candidate seeds must have the top bit set")
        pre = dict(excl)
        pre.update(other_sealed_sets(root, experiment))
        ov = {f"{sp}~{name}": sum(1 for x in cands[sp] if x in o) for sp in splits for name, o in pre.items()}
        if len(splits) == 2:
            ov["SAME~NOVEL-PARAM"] = len(set(cands["SAME"]) & set(cands["NOVEL-PARAM"]))
        if any(ov.values()):
            raise SealError(f"candidate seeds overlap excluded sets (counts only): "
                            f"{ {k: v for k, v in ov.items() if v} }; nothing written")
        old = os.umask(0o077)
        try:
            _write_private(d / SALT_FILE, salt.encode())
            _write_private(d / REQUEST_FILE, json.dumps({"request": req, "created_at": _now(),
                                                          "code_commit": code_commit}, indent=1).encode())
        finally:
            os.umask(old)
        resumed = False
    allexcl = dict(excl)
    allexcl.update(other_sealed_sets(root, experiment))
    chunk = int(chunk or max(1, workers))
    _init_worker(salts_hex)
    pool = None
    written = 0
    selected, stats, recs_all, used = {}, {}, {}, set()
    try:
        for sp in splits:
            n = int(n_per_split[sp])
            cands = derive_seeds(salt, N[sp], experiment, sp)
            cd = _cand_dir(d, sp)
            _private_dir(cd)
            recs = _records(d, sp)
            sel, idx, n_exh, n_exc = [], 0, 0, 0
            jobs_kw = req["generator_kwargs"][sp]
            while len(sel) < n:
                if idx >= N[sp]:
                    raise SealError(f"{sp}: {N[sp]} candidates tried, {len(sel)} of {n} worlds sealed (exhausted "
                                    f"{n_exh}, excluded {n_exc}); raise max_candidates_factor in a NEW experiment")
                if idx not in recs:
                    todo = [i for i in range(idx, min(N[sp], idx + chunk)) if i not in recs]
                    jobs = [(cfgs[sp].to_json(), cands[i], bool(admit), generator, jobs_kw) for i in todo]
                    if workers > 1 and len(jobs) > 1:
                        if pool is None:
                            pool = mp.get_context("spawn").Pool(workers, initializer=_init_worker,
                                                                initargs=(salts_hex,))
                        res = pool.map(_candidate, jobs, chunksize=1)
                    else:
                        res = [_candidate(j) for j in jobs]
                    for i, (status, p_, s_, info) in zip(todo, res):
                        rec = {"index": int(i), "seed_requested": int(cands[i]), "status": status, "split": sp}
                        if status == "admitted":
                            wb = _world_bytes(p_, s_)
                            _atomic_private(cd / f"{i:06d}.npz", wb)
                            rec.update(seed_used=int(info["seed_used"]), summary=info, npz_sha256=_sha(wb))
                        else:
                            rec["reason"] = info
                        _atomic_private(cd / f"{i:06d}.json", json.dumps(rec).encode())
                        recs[i] = rec
                        written += 1
                        if stop_after is not None and written >= int(stop_after):
                            raise MintInterrupted(f"stopped after {written} candidate records (test hook)")
                    if log:
                        log(f"{sp}: candidates {idx}..{todo[-1]} recorded")
                rec = recs[idx]
                if rec["status"] != "admitted":
                    n_exh += 1
                elif _excluded(rec, used, allexcl):
                    n_exc += 1
                else:
                    sel.append(idx)
                    used.add(int(rec["seed_used"]))
                idx += 1
            selected[sp] = sel
            recs_all[sp] = recs
            stats[sp] = {"candidates_used": idx, "exhausted": n_exh, "excluded": n_exc,
                         "recorded_beyond": sum(1 for i in recs if i >= idx)}
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    # assemble (every selected world is on disk); the receipt is written last
    from ...env.pool import WorldPool
    pools, data = {}, {}
    for sp in splits:
        params, states, summaries = [], [], []
        for i in selected[sp]:
            wb = (_cand_dir(d, sp) / f"{i:06d}.npz").read_bytes()
            if _sha(wb) != recs_all[sp][i]["npz_sha256"]:
                raise SealError(f"{sp}: candidate {i}: world file differs from its record")
            p_, s_ = _world_from_bytes(wb)
            params.append(p_)
            states.append(s_)
            summaries.append(recs_all[sp][i]["summary"])
        pools[sp] = WorldPool(cfgs[sp], [recs_all[sp][i]["seed_requested"] for i in selected[sp]], params, states,
                              summaries)
        data[sp] = _pool_bytes(pools[sp])
    _init_worker(salts_hex)
    viol = {sp: sum(len(mechsplit.violations(cfgs[sp], p_)) for p_ in pools[sp].params) for sp in splits}
    if any(viol.values()):
        raise SealError(f"sealed worlds outside their split's parts (counts): {viol}; not completed")
    manifest = {"experiment": experiment, "splits": splits, "admit": bool(admit), "generator": generator,
                "generator_kwargs": req["generator_kwargs"], "generator_package_hash": req["generator_package_hash"],
                "generator_split": {sp: req["generator_kwargs"][sp].get("split") for sp in splits},
                "cfg": req["cfg"], "selected_indices": selected,
                "seeds_requested": {sp: [int(x) for x in pools[sp].seeds] for sp in splits},
                "seeds_used": {sp: [int(x) for x in pools[sp].seeds_used] for sp in splits},
                "summaries": {sp: pools[sp].summaries for sp in splits}, "candidates": stats,
                "generator_source_hash": req["generator_source_hash"]}
    mbytes = json.dumps(manifest, indent=1).encode()
    split_receipt = json.loads((d / SPLITS_RECEIPT).read_bytes())
    receipt = {"experiment": experiment, "splits": splits, "n_worlds": {sp: len(selected[sp]) for sp in splits},
               "sha256_commitment": {sp: seed_commitment(manifest["seeds_requested"][sp]) for sp in splits},
               "pool_sha256": {sp: _sha(data[sp]) for sp in splits}, "pool_manifest_sha256": _sha(mbytes),
               "generator_source_hash": manifest["generator_source_hash"], "admit": bool(admit),
               "generator": generator, "generator_package_hash": manifest["generator_package_hash"],
               "split_salt_commitments": split_receipt["salt_commitments"],
               "candidates": stats, "resumed": bool(resumed),
               "n_seed_walks": {sp: int(sum(1 for a_, b_ in zip(pools[sp].seeds, pools[sp].seeds_used) if a_ != b_))
                                for sp in splits},
               "disjoint_from": {name: {"n_seeds": len(other), "overlap": 0} for name, other in allexcl.items()},
               "created_at": _now(), "code_commit": code_commit, "concurrent_training_processes": len(live),
               "salt": "fresh secrets.token_hex(32), stored only in the experiment's sealed directory (0600), never "
                       "in an environment variable; minted after training, kept across resumed calls",
               "isolation": "procedural: all processes run as root on this host; the jailed evaluator role "
                            "(iso.evaluator, separate uid) is not used by this minting"}
    old = os.umask(0o077)
    try:
        for sp in splits:
            _atomic_private(d / pool_file(sp), data[sp])
        _atomic_private(d / MANIFEST_FILE, mbytes)
        _atomic_private(d / RECEIPT_FILE, json.dumps(receipt, indent=1).encode())
    finally:
        os.umask(old)
    return receipt


def permissions_report(experiment: str, root=SEALED_ROOT) -> dict:
    """Modes of the experiment directory and of everything below it (directories 0700, files 0600)."""
    d = experiment_dir(experiment, root)
    files, dirs = {}, {str(d): oct(stat.S_IMODE(d.stat().st_mode))}
    for dp, dns, fns in os.walk(d):
        for x in dns:
            dirs[os.path.join(dp, x)] = oct(stat.S_IMODE(os.stat(os.path.join(dp, x)).st_mode))
        for f in fns:
            files[os.path.relpath(os.path.join(dp, f), d)] = oct(stat.S_IMODE(os.stat(os.path.join(dp, f)).st_mode))
    ok = all(m == oct(0o700) for m in dirs.values()) and all(m == oct(0o600) for m in files.values())
    return {"dir_mode": dirs[str(d)], "n_files": len(files), "n_dirs": len(dirs), "ok": bool(ok),
            "bad": sorted([k for k, m in files.items() if m != oct(0o600)] + [k for k, m in dirs.items()
                                                                              if m != oct(0o700)])[:20]}


def load_verified(experiment: str, family_cfg, root=SEALED_ROOT, registered_commitments: dict | None = None,
                  spot_check: int = 2, workers: int = 1, log=None):
    """Load and verify a completed sealed set (see the module docstring and `mint`). Returns ({split: WorldPool},
    report)."""
    from ...env.pool import generator_source_hash
    d = experiment_dir(experiment, root)
    perms = permissions_report(experiment, root)
    if not perms["ok"]:
        raise SealError(f"sealed directory permissions are not 0700/0600: {perms['bad']}")
    if not (d / RECEIPT_FILE).exists():
        raise SealError("the sealed set is not complete (no receipt)")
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
        sel = [int(i) for i in manifest["selected_indices"][sp]]
        cands = derive_seeds(salt, (max(sel) + 1) if sel else 0, experiment, sp)
        seeds = [cands[i] for i in sel]
        com = seed_commitment(seeds)
        if seeds != [int(x) for x in manifest["seeds_requested"][sp]]:
            problems.append(f"{sp}: seeds derived from the salt differ from the stored pool's seeds")
        if com != receipt["sha256_commitment"][sp]:
            problems.append(f"{sp}: seed commitment differs from the receipt")
        if registered_commitments is not None and com != registered_commitments.get(sp):
            problems.append(f"{sp}: seed commitment differs from the registered commitment")
        if json.loads(cfgs[sp].to_json()) != manifest["cfg"][sp]:
            problems.append(f"{sp}: configuration differs from the sealed pool's")
        recs = _records(d, sp)
        skipped = [i for i in range(max(sel) + 1 if sel else 0) if i not in sel]
        if any(i not in recs for i in skipped + sel):
            problems.append(f"{sp}: a candidate record below the last sealed index is missing")
        data[sp] = (d / pool_file(sp)).read_bytes()
        if _sha(data[sp]) != receipt["pool_sha256"][sp]:
            problems.append(f"{sp}: pool content hash differs from the receipt")
    if problems:
        raise SealError("; ".join(problems))
    report = {"permissions": {k: perms[k] for k in ("dir_mode", "n_files", "n_dirs", "ok")}, "splits": {}}
    for sp in manifest["splits"]:
        pool = _pool_from_bytes(cfgs[sp], data[sp], manifest["seeds_requested"][sp], manifest["summaries"][sp])
        n = len(pool)
        k = n if spot_check < 0 else min(int(spot_check), n)
        com = receipt["sha256_commitment"][sp]
        order = sorted(range(n), key=lambda i: hashlib.sha256(f"{com}/{i}".encode()).digest())[:k]
        if order:
            regen = build_pool(cfgs[sp], [pool.seeds[i] for i in order], salts_hex, workers, manifest["admit"],
                               manifest.get("generator"), (manifest.get("generator_kwargs") or {}).get(sp))
            for j, i in enumerate(order):
                if int(regen.seeds_used[j]) != int(manifest["seeds_used"][sp][i]):
                    raise SealError(f"{sp}: spot check: world {i} admits a different seed")
                for part, a_, b_ in (("params", regen.params[j], pool.params[i]), ("state", regen.states[j],
                                                                                   pool.states[i])):
                    if set(a_) != set(b_) or any(not np.array_equal(np.asarray(a_[f]), np.asarray(b_[f])) for f in a_):
                        raise SealError(f"{sp}: spot check: world {i} {part} differ from regeneration")
        pools[sp] = pool
        report["splits"][sp] = {"n_worlds": n, "sha256_commitment": com, "spot_checked_worlds": len(order),
                                "candidates": manifest["candidates"][sp]}
        if log:
            log(f"{sp}: verified, {len(order)} worlds regenerated identically")
    return pools, report
