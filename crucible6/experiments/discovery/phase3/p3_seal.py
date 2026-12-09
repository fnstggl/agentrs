#!/usr/bin/env python
"""Phase 3 sealing (EVALUATOR role; PHASE3_PREREG_DRAFT sections 3.2-3.4 and 6.7; build item 9e). DRAFT — NOT
REGISTERED: nothing here has been run against the real sealed root.

    p3_seal.py init-salts       [--sealed-root R]                     # three salts, commitments only in the receipt
    p3_seal.py build-train-pool  --runs-root DIR [--workers N]         # world side, from the train salt
    p3_seal.py mint --role eval|confirm --runs-root DIR --manifest FILE --repo DIR   # registered: pushed manifest
    p3_seal.py verify --role eval|confirm
Registered mode (the registered experiment id): the mint and every verified load (the scorer's) check the role's
salt against the commitment in the REGISTRY entry (docs/EXPERIMENT_REGISTRY.json; protocol.REGISTRY_SALT_FIELDS),
not only against its own receipt, and refuse --n / --types (test configurations are for smoke runs; D6-111).

Sealed directory (`<sealed root>/disc/<experiment id>/`, every directory 0700, every file 0600):

    salts/{train,eval,confirm}     secrets.token_hex(32) each; never in an environment variable, never printed
    salts-receipt.json             PUBLIC: sha256("crucible6/<exp>/salt-commitment/<role>/" + salt) per role
    train/receipt.json             PUBLIC facts of the training pool built from the train salt
    <role>/sets/<name>.{npz,json}  minted blocks F_t, N_t (eval) or F'_t, N'_t (confirm): worlds and manifests
    <role>/sets/<name>-records.json   their mechanism records (evaluator only)
    <role>/MINTING                 written before the mint reads a salt; closes that role's training at once
    <role>/checkpoint-manifest.json   the committed checkpoint manifest the mint verified (the scorer checks against it)
    <role>/receipt.json            PUBLIC facts of the mint; written LAST. Its existence closes that role's training
                                   (guards.training_refusals)

Seeds (draft 3.2): seed_i = sha256("crucible6/<exp>/<role>/<family>/<split>/<salt>/<i>")[:4] little-endian | 2**31
(protocol.candidate_seed). A block is the first n candidates whose world gen.disc.generate admits (its own seed
walk) and whose requested AND used seeds meet no excluded set (the training pool, the other blocks of this mint,
the other role's blocks, every other sealed set under the root, every development pool manifest under the scan
roots); a colliding candidate is skipped and counted. The final sets are re-checked disjoint before anything is
written; any overlap refuses the mint.

Mint refusals (O1, D6-106): a salt-like environment variable; a live Phase 3 training process of the role the block
decides; this role's blocks or receipt already present (never re-minted); the salt not matching its committed
receipt; the checkpoint manifest of that role's runs not committed in git (tracked and clean; with
--require-pushed, contained in a remote branch), not covering every declared run, a run not finished, or a kept
checkpoint whose bytes differ from the manifest; registered: no registry entry, an unfilled salt-commitment slot or
a receipt / salt that differs from the registered commitment (checked on the public receipt before the MINTING marker,
and on the salt itself after it). Control arms (random / frozen) never train and are no expected runs (D6-111 R7).
A run the lead declared INCOMPLETE (guards.incomplete_runs; D6-111) counts as ended. `mint --role confirm` also
refuses unless the eval receipt exists and verifies and the manifest's arms are exactly the confirm plan's (REV2 D5).
Only counts and public digests are ever printed.
"""
from __future__ import annotations

import argparse
import collections
import re
import datetime as _dt
import hashlib
import json
import os
import secrets
import stat
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
C6 = HERE.parents[2]
if str(C6 / "src") not in sys.path:
    sys.path.insert(0, str(C6 / "src"))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import guards as G  # noqa: E402
import protocol as PR  # noqa: E402


class SealError(RuntimeError):
    pass


def utc() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def seed_commitment(seeds) -> str:
    return sha256_bytes(json.dumps([int(s) for s in seeds]).encode())


def _mkdir_private(d: Path) -> Path:
    old = os.umask(0o077)
    try:
        d.mkdir(mode=0o700, parents=True, exist_ok=True)
    finally:
        os.umask(old)
    os.chmod(d, 0o700)
    return d


def _write_private(path: Path, data: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.write(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.chmod(path, 0o600)


def _code_commit() -> str:
    r = subprocess.run(["git", "-C", str(C6), "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or "unknown"


def _sdir(root, experiment_id) -> Path:
    return G.sealed_dir(root, experiment_id)


def _check_root(root, experiment_id: str, smoke: bool | None = None) -> None:
    """Registered work uses the real sealed root only, smoke work never (guards.check_root; WS-REV)."""
    smoke = (experiment_id != PR.EXPERIMENT_ID) if smoke is None else bool(smoke)
    if smoke == (experiment_id == PR.EXPERIMENT_ID):
        raise SealError("smoke work never carries the registered experiment id, registered work always does")
    try:
        G.check_root(root, smoke)
    except G.RefusedError as e:
        raise SealError(str(e)) from None


# ================================================================================================ salts
def init_salts(root, experiment_id: str = PR.EXPERIMENT_ID) -> dict:
    """Generate the three salts once; return the PUBLIC receipt (commitments only)."""
    _check_root(root, experiment_id)
    if G.salt_env_vars():
        raise SealError(f"refusing: salt-like environment variables are set {G.salt_env_vars()}")
    sdir = _sdir(root, experiment_id)
    if (sdir / "salts").exists() or (sdir / "salts-receipt.json").exists():
        raise SealError(f"{sdir} already holds salts (generated once, never regenerated)")
    _mkdir_private(Path(root))
    _mkdir_private(Path(root) / "disc")
    _mkdir_private(sdir)
    _mkdir_private(sdir / "salts")
    com = {}
    for role in PR.SALT_ROLES:
        salt = secrets.token_hex(32)
        _write_private(sdir / "salts" / role, salt.encode())
        com[role] = sha256_bytes((PR.salt_commitment_label(experiment_id, role) + salt).encode())
        del salt
    receipt = {"experiment": experiment_id, "kind": "phase3 salt commitments", "commitments": com,
               "commitment_rule": "sha256('crucible6/<exp>/salt-commitment/<role>/' + salt)",
               "protocol_sha256": PR.protocol_sha256(), "code_commit": _code_commit(), "created_at": utc(),
               "salt": "secrets.token_hex(32) per role, stored only in the sealed directory (0600)"}
    _write_private(sdir / "salts-receipt.json", json.dumps(receipt, indent=1, sort_keys=True).encode())
    return receipt


def registered_salt_commitment(experiment_id: str, role: str, registry=None) -> str:
    """The role's salt commitment as REGISTERED: the entry `experiment_id` of the experiment registry (default
    protocol.EXPERIMENT_REGISTRY), field protocol.REGISTRY_SALT_FIELDS[role]. Refuses when the entry is absent or
    duplicated, or the field is not a filled 64-hex commitment (an open [[SLOT ...]] included)."""
    path = Path(registry or PR.EXPERIMENT_REGISTRY)
    try:
        d = json.loads(path.read_bytes())
    except (OSError, ValueError) as e:
        raise SealError(f"the experiment registry {path} cannot be read ({type(e).__name__})") from None
    entries = [e for e in d.get("experiments", []) if isinstance(e, dict) and e.get("id") == experiment_id]
    if len(entries) != 1:
        raise SealError(f"the experiment registry holds {len(entries)} entries {experiment_id!r}; registered work needs "
                        "exactly one (the registration commit)")
    v = entries[0]
    for k in PR.REGISTRY_SALT_FIELDS[role]:
        v = v.get(k) if isinstance(v, dict) else None
    if not isinstance(v, str) or not re.fullmatch(r"[0-9a-f]{64}", v):
        raise SealError(f"the registry entry's {role} salt commitment ({'/'.join(PR.REGISTRY_SALT_FIELDS[role])}) is "
                        "not a filled sha256")
    return v


def read_salt(sdir: Path, experiment_id: str, role: str, registered: str | None = None) -> str:
    """The role's salt, after checking it against the committed receipt (and the registry's commitment)."""
    rec = json.loads((sdir / "salts-receipt.json").read_bytes())
    salt = (sdir / "salts" / role).read_bytes().decode()
    c = sha256_bytes((PR.salt_commitment_label(experiment_id, role) + salt).encode())
    if c != rec["commitments"][role]:
        raise SealError(f"the {role} salt does not match its committed receipt")
    if registered is not None and c != registered:
        raise SealError(f"the {role} salt does not match the registered commitment")
    return salt


# ================================================================================================ exclusions
def _seeds_in(obj) -> set:
    out = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in ("seeds_requested", "seeds_used", "seeds") and isinstance(v, list):
                out |= {int(s) for s in v if isinstance(s, int)}
            else:
                out |= _seeds_in(v)
    elif isinstance(obj, list):
        for v in obj:
            if isinstance(v, (dict, list)):
                out |= _seeds_in(v)
    return out


def scan_pool_manifests(roots, max_depth: int = 6, skip=()) -> dict:
    """{path: seeds} of every development pool manifest (manifest.json / pool-*.json) under the roots."""
    out = {}
    skip = {Path(s).resolve() for s in skip}
    for root in roots or ():
        root = Path(root)
        if not root.is_dir():
            continue
        base = len(root.resolve().parts)
        for dirpath, dirs, files in os.walk(root):
            p = Path(dirpath).resolve()
            if len(p.parts) - base >= max_depth or p in skip:
                dirs[:] = []
                continue
            for f in files:
                if f == "manifest.json" or (f.startswith("pool-") and f.endswith(".json")):
                    try:
                        s = _seeds_in(json.loads((p / f).read_bytes()))
                    except (OSError, ValueError):
                        continue
                    if s:
                        out[f"dev:{p / f}"] = s
    return out


def other_sealed_sets(root, own_sdir: Path) -> dict:
    """Seeds of every other sealed set under the root (L-series pool.json; other Phase 3 style experiments)."""
    out = {}
    root = Path(root)
    if not root.is_dir():
        return out
    for sub in sorted(root.iterdir()):
        f = sub / "pool.json"
        if f.is_file():
            out[f"sealed:{sub.name}"] = _seeds_in(json.loads(f.read_bytes()))
    disc = root / "disc"
    if disc.is_dir():
        for exp in sorted(disc.iterdir()):
            if exp.resolve() == own_sdir.resolve():
                continue
            for f in sorted(exp.glob("*/sets/*.json")):
                if not f.name.endswith("-records.json"):
                    out[f"sealed:{exp.name}/{f.parent.parent.name}/{f.stem}"] = _seeds_in(json.loads(f.read_bytes()))
    return out


def own_sets(sdir: Path, role: str) -> dict:
    out = {}
    for f in sorted((sdir / role / "sets").glob("*.json")) if (sdir / role / "sets").is_dir() else []:
        if not f.name.endswith("-records.json"):
            out[f"{role}:{f.stem}"] = _seeds_in(json.loads(f.read_bytes()))
    return out


def train_pool_seeds(runs_root) -> dict:
    m = Path(runs_root) / "pools" / "manifest.json"
    if not m.exists():
        return {}
    man = json.loads(m.read_bytes())
    t = man.get("pools", {}).get("train")
    return {"train_pool": _seeds_in(t)} if t else {}


# ================================================================================================ selection
def select(experiment_id: str, role: str, family: str, split: str, salt: str, n: int, excluded: dict,
           workers: int = 1, batch: int | None = None, log=None) -> dict:
    """The first n admitted candidates whose requested and used seeds meet no excluded set and no earlier choice."""
    from crucible6.gen import disc
    chosen_p, chosen_s, chosen_r, req, used, summ = [], [], [], [], [], []
    skipped = collections.Counter()
    skipped_idx = []
    taken = set()
    i = 0
    bs = int(batch or max(4, 2 * max(1, workers)))
    cfg = None
    while len(req) < n:
        cands = [PR.candidate_seed(experiment_id, role, family, split, salt, i + j) for j in range(bs)]
        pool, recs = disc.build_pool(family, len(cands), split, workers=workers, seeds=cands)
        cfg = pool.cfg
        for j, c in enumerate(cands):
            if len(req) >= n:
                break
            u = int(pool.summaries[j]["seed_used"])
            hits = [k for k, s in excluded.items() if c in s or u in s]
            if c in taken or u in taken:
                hits.append("this block")
            if hits:
                skipped.update(hits)
                skipped_idx.append(i + j)
                continue
            taken |= {c, u}
            req.append(int(c))
            used.append(u)
            summ.append(dict(pool.summaries[j], candidate_index=i + j))
            chosen_p.append(pool.params[j])
            chosen_s.append(pool.states[j])
            chosen_r.append(recs[j])
        i += bs
        if log:
            log(f"{family}/{split}: {len(req)}/{n} admitted after {i} candidates")
    last = summ[-1]["candidate_index"] if summ else -1
    return {"cfg": cfg, "params": chosen_p, "states": chosen_s, "records": chosen_r, "seeds_requested": req,
            "seeds_used": used, "summaries": summ, "candidates_tried": last + 1,
            "skipped": dict(skipped), "skipped_indices": [k for k in skipped_idx if k <= last]}


def _pool_of(sel: dict):
    from crucible6.env.pool import WorldPool
    return WorldPool(sel["cfg"], list(sel["seeds_requested"]), sel["params"], sel["states"], sel["summaries"])


def _set_files(sel: dict, name: str, family: str, split: str):
    from crucible6.env.pool import generator_source_hash
    from crucible6.evalx import l1a2_sealed as S
    data = S.pool_bytes(_pool_of(sel))
    manifest = {"name": name, "family": family, "split": split, "cfg": json.loads(sel["cfg"].to_json()),
                "seeds_requested": sel["seeds_requested"], "seeds_used": sel["seeds_used"],
                "summaries": sel["summaries"], "candidates_tried": sel["candidates_tried"],
                "skipped": sel["skipped"], "skipped_indices": sel["skipped_indices"],
                "generator_source_hash": generator_source_hash()}
    from crucible6.gen.disc import common
    mbytes = json.dumps(manifest, indent=1, sort_keys=True).encode()
    rbytes = json.dumps(sel["records"], indent=1, sort_keys=True, default=common._jsonable).encode()
    return data, mbytes, rbytes, manifest


def _check_disjoint(named: dict) -> dict:
    """{a|b: overlap count} over every pair of named seed sets; refuses on any overlap."""
    names = sorted(named)
    over = {}
    for x in range(len(names)):
        for y in range(x + 1, len(names)):
            k = len(named[names[x]] & named[names[y]])
            if k:
                over[f"{names[x]}|{names[y]}"] = k
    return over


# ================================================================================================ training pool
def build_train_pool(root, runs_root, experiment_id: str = PR.EXPERIMENT_ID, n: int = PR.TRAIN_POOL_WORLDS,
                     workers: int = 1, scan_roots=(), log=None) -> dict:
    """World side, at registration: the training pool from the train salt (read once). Writes the pool (learner
    visible) and its manifest under runs_root/pools, the records under runs_root/evaluator (0700/0600) and the
    public train receipt in the sealed directory."""
    from crucible6.env.pool import generator_source_hash
    _check_root(root, experiment_id)
    if G.salt_env_vars():
        raise SealError(f"refusing: salt-like environment variables are set {G.salt_env_vars()}")
    sdir = _sdir(root, experiment_id)
    runs_root = Path(runs_root)
    if (runs_root / "pools" / "pool-train.npz").exists() or (sdir / "train" / "receipt.json").exists():
        raise SealError("the training pool exists already (built once)")
    salt = read_salt(sdir, experiment_id, "train")
    excluded = {**other_sealed_sets(root, sdir), **scan_pool_manifests(scan_roots, skip=[runs_root])}
    sel = select(experiment_id, "train", PR.TRAIN_FAMILY, "train", salt, n, excluded, workers=workers, log=log)
    del salt
    mine = set(sel["seeds_requested"]) | set(sel["seeds_used"])
    over = {k: len(mine & v) for k, v in excluded.items() if mine & v}
    if over:
        raise SealError(f"training-pool seeds overlap excluded sets (counts only): {over}")
    pool = _pool_of(sel)
    (runs_root / "pools").mkdir(parents=True, exist_ok=True)
    pool._save(runs_root / "pools", "train")
    ev = _mkdir_private(runs_root / "evaluator")
    from crucible6.gen import disc
    rp = ev / "records-train.json"
    disc.save_records(rp, sel["records"])
    os.chmod(rp, 0o600)
    mt = collections.Counter(r["mtype"] for r in sel["records"])
    npz = runs_root / "pools" / "pool-train.npz"
    entry = {"family": PR.TRAIN_FAMILY, "split": "train", "n_worlds": len(pool), "cfg_json": pool.cfg.to_json(),
             "seeds_requested": sel["seeds_requested"], "seeds_used": sel["seeds_used"],
             "seed_commitment": seed_commitment(sel["seeds_requested"]),
             "pool_npz_sha256": sha256_bytes(npz.read_bytes()), "records_sha256": sha256_bytes(rp.read_bytes()),
             "mtype_counts": dict(sorted(mt.items())), "source": "train salt (sealed)"}
    from crucible6.discovery import worlds as WD
    ws = WD.WorldSet(pool.cfg, [dict(p) for p in pool.params], [dict(s) for s in pool.states],
                     [f"train/{i}" for i in range(len(pool))], list(pool.seeds), {})
    entry["content_sha256"] = ws.content_sha256()
    man = {"schema": "crucible6/phase3-pools/v1", "experiment_id": experiment_id,
           "generator_source_hash": generator_source_hash(), "created_utc": utc(), "pools": {"train": entry}}
    (runs_root / "pools" / "manifest.json").write_text(json.dumps(man, indent=1, sort_keys=True))
    _mkdir_private(sdir / "train")
    receipt = {"experiment": experiment_id, "kind": "phase3 training pool", "n_worlds": len(pool),
               "seed_commitment": entry["seed_commitment"], "content_sha256": entry["content_sha256"],
               "pool_npz_sha256": entry["pool_npz_sha256"], "records_sha256": entry["records_sha256"],
               "candidates_tried": sel["candidates_tried"], "skipped": sel["skipped"],
               "disjoint_from": {k: {"n_seeds": len(v), "overlap": 0} for k, v in excluded.items()},
               "protocol_sha256": PR.protocol_sha256(), "code_commit": _code_commit(), "created_at": utc()}
    _write_private(sdir / "train" / "receipt.json", json.dumps(receipt, indent=1, sort_keys=True).encode())
    return receipt


# ================================================================================================ checkpoint manifest
def git_committed(path: Path, repo: Path, require_pushed: bool = False) -> dict:
    """The file is tracked and clean at HEAD (and, optionally, its last commit is on a remote branch)."""
    rel = os.path.relpath(Path(path).resolve(), Path(repo).resolve())
    r = subprocess.run(["git", "-C", str(repo), "ls-files", "--error-unmatch", rel], capture_output=True, text=True)
    if r.returncode != 0:
        raise SealError(f"the checkpoint manifest {rel} is not tracked by git (commit and push it before the mint)")
    r = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--", rel], capture_output=True, text=True)
    if r.stdout.strip():
        raise SealError(f"the checkpoint manifest {rel} differs from its committed version")
    c = subprocess.run(["git", "-C", str(repo), "log", "-1", "--format=%H", "--", rel], capture_output=True,
                       text=True).stdout.strip()
    out = {"path": rel, "commit": c, "pushed": None}
    if require_pushed:
        b = subprocess.run(["git", "-C", str(repo), "branch", "-r", "--contains", c], capture_output=True, text=True)
        if not b.stdout.strip():
            raise SealError(f"the checkpoint manifest's commit {c[:12]} is on no remote branch (push it first)")
        out["pushed"] = True
    return out


def expected_runs(train_role: str, smoke: bool, arms=None) -> list:
    arms = tuple(arms) if arms else PR.LEARNING_ARMS
    return [PR.run_id(a, s, train_role) for a in arms for s in PR.seeds_for(train_role, smoke)]


def check_checkpoint_manifest(manifest_file, repo, mint_role: str, runs_root, experiment_id: str, smoke: bool,
                              require_pushed: bool = False) -> dict:
    """The committed manifest of every kept checkpoint of the role's runs equals the run tree, and every run ended."""
    train_role = {v: k for k, v in PR.TRAIN_ROLE_MINT.items()}[mint_role]
    git = git_committed(Path(manifest_file), Path(repo), require_pushed)
    raw = Path(manifest_file).read_bytes()
    man = json.loads(raw)
    if man.get("experiment_id") != experiment_id or man.get("role") != train_role:
        raise SealError(f"the manifest is for {man.get('experiment_id')}/{man.get('role')}, not "
                        f"{experiment_id}/{train_role}")
    arms = None
    if train_role == "confirm":               # the runs of the plan's TRAINING arms; a control has none (R7)
        arms = [a for a in man.get("arms", []) if a in PR.LEARNING_ARMS + tuple(PR.OPTIONAL_ARMS)]
        if not arms:
            raise SealError("the confirmation manifest names no training arm")
    want = expected_runs(train_role, smoke, arms)
    missing = [r for r in want if r not in man["runs"]]
    if missing:
        raise SealError(f"the manifest lacks runs {missing}")
    try:
        incomplete = G.incomplete_runs(runs_root)        # declared by the lead (D6-111): ended, never resumed
    except G.RefusedError as e:
        raise SealError(str(e)) from None
    for rid in want:
        m = man["runs"][rid]
        st = json.loads((Path(runs_root) / "runs" / rid / "state.json").read_bytes())
        ended = st["status"] == "completed" or (st["status"] == "incomplete" and rid in incomplete)
        if not ended or m["status"] != st["status"]:
            raise SealError(f"run {rid} has not ended ({st['status']})")
        if [c["checkpoint_sha256"] for c in st["checkpoints"]] != [c["sha256"] for c in m["checkpoints"]]:
            raise SealError(f"run {rid}: the run's checkpoints differ from the committed manifest")
        for c in m["checkpoints"]:
            if c.get("path") and Path(c["path"]).exists():
                if hashlib.sha256(Path(c["path"]).read_bytes()).hexdigest() != c["sha256"]:
                    raise SealError(f"run {rid}: a kept checkpoint's bytes differ from the manifest")
        rr = Path(st["run_record"])
        if hashlib.sha256(rr.read_bytes()).hexdigest() != m["run_record_sha256"]:
            raise SealError(f"run {rid}: the run record changed after the manifest")
    return {"manifest_sha256": sha256_bytes(raw), "git": git, "runs": len(want),
            "incomplete_runs": sorted(r for r in want if r in incomplete), "arms": arms or list(PR.LEARNING_ARMS)}


def confirm_preconditions(root, runs_root, manifest: dict, ck: dict, experiment_id: str, smoke: bool,
                          log=None) -> dict:
    """`mint --role confirm` (REV_PHASE3_FINAL D5; lead, round 4): the EVAL receipt exists and verifies
    (load_verified: permissions, salt against receipt and, registered, the registry; seeds, hashes, a regenerated
    world per set, the copied checkpoint manifest), and the confirmation arms are EXACTLY the confirm plan's: its
    training arms equal the manifest's, and the plan's arms equal the manifest's arms plus the controls it did not
    train. The plan is the driver's <runs root>/plans/confirm-plan.json, for this experiment and the declared
    confirmation seeds. Any failure refuses (nothing is written)."""
    sdir = _sdir(root, experiment_id)
    if not (sdir / "eval" / "receipt.json").exists():
        raise SealError("refusing the confirm mint: no eval mint receipt (confirmation follows the primary scoring)")
    try:
        _, rep = load_verified(root, "eval", experiment_id, spot_check=1, allow_test=smoke, log=log)
    except (SealError, OSError, ValueError, KeyError) as e:
        raise SealError(f"refusing the confirm mint: the eval receipt does not verify ({type(e).__name__}: {e})") \
            from None
    pf = Path(runs_root) / "plans" / "confirm-plan.json"
    if not pf.exists():
        raise SealError("refusing the confirm mint: no confirm plan (phase3_driver.py confirm-plan)")
    plan = json.loads(pf.read_bytes())
    if plan.get("experiment_id") != experiment_id or list(plan.get("seeds", [])) != \
            list(PR.seeds_for("confirm", smoke)):
        raise SealError("refusing the confirm mint: the confirm plan is for another experiment or other seeds")
    trains = PR.LEARNING_ARMS + tuple(PR.OPTIONAL_ARMS)
    plan_train = sorted(a for a, e in plan.get("arms", {}).items() if a in trains and e.get("training", True))
    if not plan_train:
        raise SealError("refusing the confirm mint: the confirm plan names no training arm")
    man_all = set(manifest.get("arms", [])) | set(manifest.get("controls_not_trained", []))
    if sorted(ck["arms"]) != plan_train or man_all != set(plan.get("arms", {})):
        raise SealError(f"refusing the confirm mint: the manifest's arms {sorted(man_all)} (training "
                        f"{sorted(ck['arms'])}) are not exactly the confirm plan's {sorted(plan.get('arms', {}))} "
                        f"(training {plan_train})")
    return {"eval_receipt_verified": True, "eval_sets": sorted(rep["sets"]), "plan_arms": sorted(plan["arms"]),
            "plan_training_arms": plan_train, "plan_sha256": sha256_bytes(pf.read_bytes())}


# ================================================================================================ mint
def mint(root, mint_role: str, runs_root, manifest_file, repo, experiment_id: str = PR.EXPERIMENT_ID,
         n: int = PR.W_BLOCK, types=PR.TYPES, workers: int = 1, smoke: bool = False, require_pushed: bool = False,
         scan_roots=(), log=None) -> dict:
    """Mint the role's blocks (F_t, N_t per type) once, after its training has ended; returns the public receipt."""
    if mint_role not in PR.MINT_ROLES:
        raise SealError(f"unknown mint role {mint_role!r}")
    _check_root(root, experiment_id, smoke)
    if not smoke:
        require_pushed = True                    # git order (D6-89 F2) is mandatory for a registered mint (WS-REV)
    ref = G.mint_refusals(mint_role, smoke, runs_root)
    if ref:
        raise SealError("refusing to mint: " + "; ".join(ref))
    sdir = _sdir(root, experiment_id)
    out = sdir / mint_role
    if (out / "receipt.json").exists() or (out / "sets").exists() or (out / G.MARKER).exists():
        raise SealError(f"the {mint_role} blocks exist already or a mint was started (minted once, never re-minted)")
    ck = check_checkpoint_manifest(manifest_file, repo, mint_role, runs_root, experiment_id, smoke, require_pushed)
    registered = None
    if not smoke:            # the PUBLIC receipt against the registry first: a mismatch refuses before the marker (R5)
        registered = registered_salt_commitment(experiment_id, mint_role)
        rec = json.loads((sdir / "salts-receipt.json").read_bytes())
        if rec["commitments"].get(mint_role) != registered:
            raise SealError(f"the {mint_role} salt receipt does not match the registered commitment")
    if mint_role == "confirm":        # REV2 D5 (lead, round 4): fail-closed BEFORE the marker
        confirm_preconditions(root, runs_root, json.loads(Path(manifest_file).read_bytes()), ck, experiment_id,
                              smoke, log)
    # O1: the marker closes the role's training BEFORE any salt is read; a training process re-checks it after taking
    # its lock, and the mint checks the locks after writing the marker, so one of the two always sees the other
    _mkdir_private(sdir)
    _mkdir_private(out)
    _write_private(out / G.MARKER, json.dumps({"pid": os.getpid(), "started": utc(), "role": mint_role}).encode())
    live = G.live_training(mint_role, smoke, runs_root)
    if live:
        os.remove(out / G.MARKER)
        raise SealError(f"refusing to mint: training of the role is alive ({', '.join(live)})")
    salt = read_salt(sdir, experiment_id, mint_role, registered)
    other = "confirm" if mint_role == "eval" else "eval"
    excluded = {**train_pool_seeds(runs_root), **own_sets(sdir, other), **other_sealed_sets(root, sdir),
                **scan_pool_manifests(scan_roots, skip=[runs_root])}
    if "train_pool" not in excluded:
        raise SealError("no training-pool manifest under the runs root (build it first)")
    sels = {}
    for t in types:
        for kind, split in PR.SET_SPLITS.items():
            name = PR.set_name(kind, t, mint_role)
            fam = PR.TYPE_FAMILY[t]
            ex = dict(excluded, **{f"mint:{k}": set(v["seeds_requested"]) | set(v["seeds_used"])
                                   for k, v in sels.items()})
            sels[name] = select(experiment_id, mint_role, fam, split, salt, n, ex, workers=workers, log=log)
            sels[name]["family"], sels[name]["split"] = fam, split
    del salt
    named = {f"mint:{k}": set(v["seeds_requested"]) | set(v["seeds_used"]) for k, v in sels.items()}
    over = _check_disjoint({**named, **excluded})
    over = {k: v for k, v in over.items() if "mint:" in k}
    if over:
        raise SealError(f"minted seeds overlap (counts only): {over}; nothing written")
    if not all(s >= 2 ** 31 for v in sels.values() for s in v["seeds_requested"]):
        raise SealError("requested sealed seeds must have the top bit set")
    files = {name: _set_files(sel, name, sel["family"], sel["split"]) for name, sel in sels.items()}
    live = G.live_training(mint_role, smoke, runs_root)       # re-checked immediately before anything is written
    if live:
        raise SealError(f"training of the role started during the mint ({', '.join(live)}); nothing written, the "
                        "marker stays (training closed): a deviation for the lead")
    sd = _mkdir_private(out / "sets")
    mbytes_ck = Path(manifest_file).read_bytes()             # the committed manifest the scorer checks against
    if sha256_bytes(mbytes_ck) != ck["manifest_sha256"]:
        raise SealError("the checkpoint manifest changed during the mint")
    _write_private(out / "checkpoint-manifest.json", mbytes_ck)
    sets_pub = {}
    for name, (data, mbytes, rbytes, manifest) in files.items():
        _write_private(sd / f"{name}.npz", data)
        _write_private(sd / f"{name}.json", mbytes)
        _write_private(sd / f"{name}-records.json", rbytes)
        sets_pub[name] = {"family": manifest["family"], "split": manifest["split"], "n_worlds": len(
            manifest["seeds_requested"]), "seed_commitment": seed_commitment(manifest["seeds_requested"]),
            "seeds_used_commitment": seed_commitment(manifest["seeds_used"]), "pool_sha256": sha256_bytes(data),
            "manifest_sha256": sha256_bytes(mbytes), "records_sha256": sha256_bytes(rbytes),
            "candidates_tried": manifest["candidates_tried"], "skipped": manifest["skipped"]}
    salts = json.loads((sdir / "salts-receipt.json").read_bytes())
    receipt = {"experiment": experiment_id, "kind": f"phase3 {mint_role} blocks", "role": mint_role,
               "sets": sets_pub, "salt_commitment": salts["commitments"][mint_role],
               "checkpoint_manifest": ck, "disjoint_from": {k: {"n_seeds": len(v), "overlap": 0}
                                                            for k, v in excluded.items()},
               "protocol_sha256": PR.protocol_sha256(), "code_commit": _code_commit(), "created_at": utc(),
               "smoke": bool(smoke), "test_config": bool(n != PR.W_BLOCK or tuple(types) != PR.TYPES),
               "isolation": "procedural (root on this host); git order is the tamper evidence; minted after the "
                            "role's training ended and its checkpoint manifest was committed"}
    _write_private(out / "receipt.json", json.dumps(receipt, indent=1, sort_keys=True).encode())
    return receipt


# ================================================================================================ verified loading
def permissions_report(sdir: Path, mint_role: str) -> dict:
    bad = []
    for d in (sdir, sdir / "salts", sdir / mint_role, sdir / mint_role / "sets"):
        if stat.S_IMODE(d.stat().st_mode) != 0o700:
            bad.append(str(d))
    for f in list((sdir / mint_role / "sets").iterdir()) + [sdir / mint_role / "receipt.json"]:
        if stat.S_IMODE(f.stat().st_mode) != 0o600:
            bad.append(str(f))
    return {"ok": not bad, "bad": bad}


def load_verified(root, mint_role: str, experiment_id: str = PR.EXPERIMENT_ID, registered: str | None = None,
                  spot_check: int = 4, allow_test: bool = False, log=None) -> tuple:
    """({set name: (WorldSet, records)}, report): permissions; salt -> commitment (receipt, registry); every set's
    requested seeds are the salt's candidates in order, at the recorded indices; content hashes equal the receipt;
    `spot_check` worlds per set regenerated from their seeds and compared field by field, records included."""
    import numpy as np
    from crucible6.discovery import worlds as WD
    from crucible6.env.pool import generator_source_hash
    from crucible6.evalx import l1a2_sealed as S
    from crucible6.gen import disc
    from crucible6.gen.disc import common
    _check_root(root, experiment_id)
    sdir = _sdir(root, experiment_id)
    perms = permissions_report(sdir, mint_role)
    if not perms["ok"]:
        raise SealError(f"sealed directory permissions are not 0700 / 0600: {perms['bad']}")
    receipt = json.loads((sdir / mint_role / "receipt.json").read_bytes())
    if receipt.get("test_config") and not allow_test:
        raise SealError("a test-configuration block")
    if experiment_id == PR.EXPERIMENT_ID:         # registered: always against the registry's commitment (R5)
        reg = registered_salt_commitment(experiment_id, mint_role)
        if registered is not None and registered != reg:
            raise SealError(f"the {mint_role} commitment passed differs from the registered one")
        registered = reg
    salt = read_salt(sdir, experiment_id, mint_role, registered)
    out, rep = {}, {"permissions": perms, "sets": {}}
    for name, pub in receipt["sets"].items():
        sd = sdir / mint_role / "sets"
        data, mbytes, rbytes = ((sd / f"{name}{x}").read_bytes() for x in (".npz", ".json", "-records.json"))
        problems = []
        if sha256_bytes(data) != pub["pool_sha256"] or sha256_bytes(mbytes) != pub["manifest_sha256"] or \
                sha256_bytes(rbytes) != pub["records_sha256"]:
            problems.append("content hash differs from the receipt")
        man = json.loads(mbytes)
        if seed_commitment(man["seeds_requested"]) != pub["seed_commitment"]:
            problems.append("seed commitment differs from the receipt")
        idx = [s["candidate_index"] for s in man["summaries"]]
        if idx != sorted(idx) or any(PR.candidate_seed(experiment_id, mint_role, man["family"], man["split"], salt, i)
                                     != s for i, s in zip(idx, man["seeds_requested"])):
            problems.append("sealed seeds are not the salt's candidates at the recorded indices")
        if sorted(set(range(idx[-1] + 1)) - set(idx)) != sorted(man["skipped_indices"]):
            problems.append("the skipped candidates differ from the record")
        if man["generator_source_hash"] != generator_source_hash():
            problems.append("generator source changed since minting")
        if problems:
            raise SealError(f"{name}: " + "; ".join(problems))
        cfg = disc.family_config(man["family"])
        pool = S.pool_from_bytes(cfg, data, man)
        records = json.loads(rbytes)
        order = sorted(range(len(pool)), key=lambda i: sha256_bytes(f"{pub['seed_commitment']}/{i}".encode()))
        for i in order[: len(pool) if spot_check < 0 else spot_check]:
            w = disc.generate(man["family"], man["seeds_requested"][i], man["split"])
            if int(w.seed_used) != int(man["seeds_used"][i]):
                raise SealError(f"{name}: spot check world {i} admits a different seed")
            for d1, d2 in ((w.params, pool.params[i]), (w.state0, pool.states[i])):
                for k in d2:
                    if not np.array_equal(np.asarray(d1[k]), np.asarray(d2[k])):
                        raise SealError(f"{name}: spot check world {i} field {k} differs from regeneration")
            if json.loads(json.dumps(w.record, sort_keys=True, default=common._jsonable)) != records[i]:
                raise SealError(f"{name}: spot check world {i} record differs from regeneration")
            if log:
                log(f"{name}: spot check world {i} identical to regeneration")
        ws = WD.WorldSet(cfg, [dict(p) for p in pool.params], [dict(s) for s in pool.states],
                         [f"{name}/{i}" for i in range(len(pool))], list(man["seeds_requested"]),
                         {"kind": "phase3 sealed block", "name": name, "family": man["family"],
                          "split": man["split"], "role": mint_role, "experiment": experiment_id})
        ws.provenance["set_id"] = ws.content_sha256()[:16]
        out[name] = (ws, records)
        rep["sets"][name] = {"n_worlds": len(ws), "seed_commitment": pub["seed_commitment"],
                             "spot_checked": min(len(ws), spot_check if spot_check >= 0 else len(ws))}
    del salt
    rep["receipt_sha256"] = sha256_bytes((sdir / mint_role / "receipt.json").read_bytes())
    rep["checkpoint_manifest"] = verified_checkpoint_manifest(sdir, mint_role, receipt)
    return out, rep


def verified_checkpoint_manifest(sdir: Path, mint_role: str, receipt: dict | None = None) -> dict:
    """The checkpoint manifest the mint verified and copied (its sha256 must equal the receipt's): the scorer checks
    every kept checkpoint it scores against it (WS-REV), not only against the run state."""
    receipt = receipt or json.loads((sdir / mint_role / "receipt.json").read_bytes())
    raw = (sdir / mint_role / "checkpoint-manifest.json").read_bytes()
    if sha256_bytes(raw) != receipt["checkpoint_manifest"]["manifest_sha256"]:
        raise SealError("the copied checkpoint manifest differs from the one the mint verified")
    return json.loads(raw)


# ================================================================================================ CLI
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("init-salts", "build-train-pool", "mint", "verify"))
    ap.add_argument("--sealed-root", default=PR.SEALED_ROOT)
    ap.add_argument("--experiment-id", default=PR.EXPERIMENT_ID)
    ap.add_argument("--runs-root", default=PR.RUNS_ROOT)
    ap.add_argument("--role", choices=PR.MINT_ROLES)
    ap.add_argument("--manifest")
    ap.add_argument("--repo", default=str(C6.parent))
    ap.add_argument("--require-pushed", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--scan-root", action="append", default=[])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--n", type=int, help="smoke only")
    ap.add_argument("--types", help="smoke only")
    a = ap.parse_args(argv)
    try:
        G.check_root(a.sealed_root, a.smoke)
    except G.RefusedError as e:
        raise SystemExit(str(e))
    if not a.smoke and (a.n is not None or a.types is not None):
        raise SystemExit("refused: --n / --types make a test configuration (smoke only); a registered mint or pool "
                         "uses the declared sizes and every type (D6-111)")

    def log(*x):
        print(*x, file=sys.stderr, flush=True)
    if a.action == "init-salts":
        r = init_salts(a.sealed_root, a.experiment_id)
    elif a.action == "build-train-pool":
        r = build_train_pool(a.sealed_root, a.runs_root, a.experiment_id, n=a.n or PR.TRAIN_POOL_WORLDS,
                             workers=a.workers, scan_roots=a.scan_root, log=log)
    elif a.action == "mint":
        r = mint(a.sealed_root, a.role, a.runs_root, a.manifest, a.repo, a.experiment_id, n=a.n or PR.W_BLOCK,
                 types=tuple(a.types.split(",")) if a.types else PR.TYPES, workers=a.workers, smoke=a.smoke,
                 require_pushed=a.require_pushed, scan_roots=a.scan_root, log=log)
    else:
        _, r = load_verified(a.sealed_root, a.role, a.experiment_id, log=log, allow_test=a.smoke)
    print(json.dumps(r, indent=1, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
