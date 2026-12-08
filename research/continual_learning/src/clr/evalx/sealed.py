"""Sealed seeds (PROTOCOL §2-3, DIRECTIVE Part 5 §28).

A salt (32 random bytes) lives in `$CLR_SEALED_DIR/salt.bin`, a directory OUTSIDE the repository, mode 0700. Sealed
episode seeds are HMAC-SHA256(salt, "seed|exp|cell|idx") mapped into [2^32, 2^62), disjoint by construction from public
dev / tuning seeds, which must lie in [0, 2^31). Results record only a hiding + binding commitment
sha256("clr-sealed-v1|" + seed + "|" + nonce) with nonce = HMAC(salt, "nonce|...") until the experiment is declared
final; `reveal()` then publishes (seed, nonce) so anyone can check the commitments. The learner process never sees the
directory (scrubbed environment; uid isolation makes it unreadable at the OS level).
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import time
from typing import Optional

PUBLIC_SEED_MAX = 2 ** 31
SEALED_LO, SEALED_HI = 2 ** 32, 2 ** 62
ENV_VAR = "CLR_SEALED_DIR"


class SealedError(RuntimeError):
    pass


def _forbidden_roots() -> list[str]:
    here = os.path.realpath(os.path.dirname(os.path.abspath(__file__)))
    roots = []
    p = here
    while p != os.path.dirname(p):                       # any ancestor that is a git checkout / worktree
        if os.path.exists(os.path.join(p, ".git")):
            roots.append(p)
        p = os.path.dirname(p)
    roots.append(os.path.dirname(os.path.dirname(os.path.dirname(here))))  # research root
    return roots


def is_public_seed(seed: int) -> bool:
    return 0 <= int(seed) < PUBLIC_SEED_MAX


class SealedStore:
    def __init__(self, path: Optional[str] = None, create: bool = True):
        path = path or os.environ.get(ENV_VAR)
        if not path:
            raise SealedError(f"sealed seeds need ${ENV_VAR} (a directory outside the repository)")
        path = os.path.realpath(path)
        for r in _forbidden_roots():
            if path == r or path.startswith(r + os.sep):
                raise SealedError(f"sealed directory {path} lies inside the repository ({r}): refused")
        if not os.path.isdir(path):
            if not create:
                raise SealedError(f"{path} does not exist")
            os.makedirs(path, mode=0o700)
        os.chmod(path, 0o700)
        self.path = path
        sp = os.path.join(path, "salt.bin")
        if not os.path.exists(sp):
            if not create:
                raise SealedError("salt missing")
            fd = os.open(sp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as f:
                f.write(os.urandom(32))
        with open(sp, "rb") as f:
            self._salt = f.read()
        if len(self._salt) != 32:
            raise SealedError("salt file corrupted")

    @property
    def salt_id(self) -> str:
        """Public identifier of the salt (does not reveal it)."""
        return hashlib.sha256(b"clr-salt-id|" + self._salt).hexdigest()[:16]

    def _mac(self, msg: str) -> bytes:
        return hmac.new(self._salt, msg.encode(), hashlib.sha256).digest()

    def seed(self, exp_id: str, cell: str, idx: int = 0, purpose: str = "episode") -> int:
        v = int.from_bytes(self._mac(f"seed|{purpose}|{exp_id}|{cell}|{idx}")[:8], "little")
        return SEALED_LO + v % (SEALED_HI - SEALED_LO)

    def nonce(self, exp_id: str, cell: str, idx: int = 0, purpose: str = "episode") -> str:
        return self._mac(f"nonce|{purpose}|{exp_id}|{cell}|{idx}").hex()[:32]

    @staticmethod
    def commitment(seed: int, nonce: str) -> str:
        return hashlib.sha256(f"clr-sealed-v1|{int(seed)}|{nonce}".encode()).hexdigest()

    def draw(self, exp_id: str, cell: str, idx: int = 0, purpose: str = "episode") -> tuple[int, str]:
        """(seed, commitment). The seed stays in the evaluator; only the commitment goes into results."""
        s = self.seed(exp_id, cell, idx, purpose)
        c = self.commitment(s, self.nonce(exp_id, cell, idx, purpose))
        with open(os.path.join(self.path, "ledger.jsonl"), "a") as f:   # commitment -> coordinates (no seed)
            f.write(json.dumps({"time": time.time(), "exp_id": exp_id, "cell": cell, "idx": idx, "purpose": purpose,
                                "commitment": c}) + "\n")
        return s, c

    def eval_rng_seed(self, exp_id: str, cell: str) -> int:
        """Private seed of the evaluator's own randomness (query order, canaries, single-sample subsets)."""
        return self.seed(exp_id, cell, 0, purpose="evaluator-order")

    def reveal(self, exp_id: str, cells: list[tuple[str, int]], purpose: str = "episode") -> list[dict]:
        """Openings of the commitments of a FINAL experiment (call only after the run is declared final)."""
        out = []
        for cell, idx in cells:
            s, n = self.seed(exp_id, cell, idx, purpose), self.nonce(exp_id, cell, idx, purpose)
            out.append({"cell": cell, "idx": idx, "seed": s, "nonce": n, "commitment": self.commitment(s, n)})
        return out


def check_opening(seed: int, nonce: str, commitment: str) -> bool:
    return SealedStore.commitment(seed, nonce) == commitment
