"""Phase 3 launcher and mint guards (PHASE3_PREREG_DRAFT section 3.4; D6-106 ruling 4 / item 7: O1). Standard
library only: the training launcher imports this module and nothing of the evaluator or the sealing code.

Training refusals (replacing L4-T's "refuse while the sealed directory exists", which cannot hold in Phase 3 because
the salts exist from registration on): the launcher refuses to START OR RESUME
* a primary run (seeds 50-54) once the EVAL mint receipt exists,
* a confirmation run (seeds 60-64) once the CONFIRM mint receipt exists,
* any run while a salt-like environment variable is set, or a seed outside its role's declared set,
* a smoke run whose sealed root is the real sealed root.
A receipt is checked by existence only (one stat of a public-facts file): no secret is read.

Mint refusals (p3_seal.py): no salt-like environment variable; no live Phase 3 training process of the role whose
verdicts the minted block decides (their command lines carry `phase3_driver.py train ... --role <role>`).
"""
from __future__ import annotations

import os
from pathlib import Path

import protocol as PR


class RefusedError(RuntimeError):
    pass


def salt_env_vars() -> list:
    return sorted(k for k in os.environ if "SALT" in k.upper())


def sealed_dir(root, experiment_id: str) -> Path:
    return Path(root) / "disc" / experiment_id


def receipt_path(sdir, mint_role: str) -> Path:
    if mint_role not in PR.MINT_ROLES:
        raise ValueError(mint_role)
    return Path(sdir) / mint_role / "receipt.json"


def is_real_root(root) -> bool:
    """Whether `root` names the real sealed root or a path below it (string comparison only: no filesystem access)."""
    r = os.path.normpath(os.path.abspath(str(root)))
    real = os.path.normpath(PR.SEALED_ROOT)
    return r == real or r.startswith(real + os.sep)


def training_refusals(sealed_root, experiment_id: str, role: str, seed: int, smoke: bool) -> list:
    """Reasons the launcher must refuse to start or resume this run (empty: allowed)."""
    out = []
    if salt_env_vars():
        out.append(f"salt-like environment variables are set: {salt_env_vars()}")
    if role not in PR.TRAIN_ROLE_MINT:
        return out + [f"unknown training role {role!r}"]
    if smoke and experiment_id == PR.EXPERIMENT_ID:
        out.append("a smoke run never carries the registered experiment id")
    if not smoke and experiment_id != PR.EXPERIMENT_ID:
        out.append(f"a confirmatory run carries the registered experiment id {PR.EXPERIMENT_ID!r}")
    if smoke and is_real_root(sealed_root):
        out.append("a smoke run never uses the real sealed root")
    if int(seed) not in PR.seeds_for(role, smoke):
        out.append(f"seed {seed} is not a {role} seed {PR.seeds_for(role, smoke)}")
    rp = receipt_path(sealed_dir(sealed_root, experiment_id), PR.TRAIN_ROLE_MINT[role])
    if rp.exists():
        out.append(f"the {PR.TRAIN_ROLE_MINT[role]} mint receipt exists: {role} training is closed (O1, D6-106)")
    elif (rp.parent / "sets").exists():
        out.append(f"a {PR.TRAIN_ROLE_MINT[role]} mint has started (its block directory exists): {role} training is "
                   "closed (O1, D6-106)")
    return out


def check_training_allowed(sealed_root, experiment_id: str, role: str, seed: int, smoke: bool) -> None:
    r = training_refusals(sealed_root, experiment_id, role, seed, smoke)
    if r:
        raise RefusedError("refusing to train: " + "; ".join(r))


def running_training_processes(role: str, smoke: bool, exclude_pid: int | None = None) -> list:
    """PIDs of live Phase 3 training processes of `role` (primary / confirm), smoke or registered."""
    pids = []
    me = os.getpid() if exclude_pid is None else exclude_pid
    for d in Path("/proc").iterdir():
        if not d.name.isdigit() or int(d.name) == me:
            continue
        try:
            argv = (d / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        a = [x.decode(errors="replace") for x in argv if x]
        if not any(x.endswith("phase3_driver.py") for x in a) or "train" not in a:
            continue
        r = a[a.index("--role") + 1] if "--role" in a and a.index("--role") + 1 < len(a) else None
        if r == role and (("--smoke" in a) == bool(smoke)):
            pids.append(int(d.name))
    return sorted(pids)


def mint_refusals(mint_role: str, smoke: bool) -> list:
    out = []
    if salt_env_vars():
        out.append(f"salt-like environment variables are set: {salt_env_vars()}")
    train_role = {v: k for k, v in PR.TRAIN_ROLE_MINT.items()}[mint_role]
    live = running_training_processes(train_role, smoke)
    if live:
        out.append(f"{train_role} training processes are alive (pids {live}): the {mint_role} block is minted only "
                   "after every such run has ended")
    return out
