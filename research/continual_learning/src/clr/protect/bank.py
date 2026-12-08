"""Immutable parameter banks and write masks that act on the COMMITTED state (DIRECTIVE Part 5 §17, §18; RES-F).

The point (R2-PROT H3 O3, H2 O1): protecting the *update path* (projecting a gradient, masking an optimiser step) does
not protect state that other write paths touch — decoupled weight decay, momentum carried by zero gradients, EMA
copies, normalisation running statistics, optimiser bugs, in-place edits. Here protection is enforced where state is
committed:

  ImmutableBank   read-only numpy arrays (writeable=False) + a digest fixed at sealing; `check()` re-hashes.
  WriteMask       per-leaf boolean mask (True = writable). `apply(old, new)` returns new where writable, old elsewhere.
  CommittedState  the committed state of a learner (dict of leaves). `commit(candidate)` builds the next state from a
                  candidate produced by ANY write path: immutable leaves must be bitwise equal (else WriteViolation, or
                  they are restored with policy "restore"), masked entries are taken from the committed state, the
                  attempted write energy on protected entries is logged.
  TorchCommitGuard the same for a torch module + optimiser: snapshot before a step, restore protected entries (and
                  the optimiser moments of protected entries) after it, so AdamW weight decay, momentum, EMA and
                  BatchNorm running statistics cannot move protected state.

These are integrity mechanisms (family A of Part 5 §11). They say nothing about task-level retention (family C).
"""
from __future__ import annotations

import copy
import dataclasses
from typing import Any, Mapping, Optional

import numpy as np

from ..verify import array_digest


class WriteViolation(RuntimeError):
    """A candidate state changes an immutable leaf (policy "raise")."""


class ImmutableBank:
    """A sealed parameter bank: arrays copied, made read-only, digest recorded at sealing."""

    def __init__(self, arrays: Mapping[str, np.ndarray], name: str = "bank"):
        self.name = name
        self._arrays = {}
        for k, a in arrays.items():
            b = np.array(a, copy=True)
            b.setflags(write=False)
            self._arrays[k] = b
        self.digest = self._digest()

    def _digest(self) -> dict:
        return {k: array_digest(a) for k, a in sorted(self._arrays.items())}

    def __getitem__(self, k: str) -> np.ndarray:
        return self._arrays[k]

    def keys(self):
        return self._arrays.keys()

    def items(self):
        return self._arrays.items()

    def check(self) -> list:
        """Names of arrays whose content no longer matches the sealing digest (empty = intact)."""
        now = self._digest()
        return sorted(k for k in self.digest if now.get(k) != self.digest[k]) + sorted(set(now) - set(self.digest))

    def to_state(self) -> dict:
        return {"name": self.name, "arrays": {k: np.array(a) for k, a in self._arrays.items()},
                "digest": dict(self.digest)}

    @staticmethod
    def from_state(sd: Mapping) -> "ImmutableBank":
        b = ImmutableBank(sd["arrays"], sd.get("name", "bank"))
        if b.digest != dict(sd["digest"]):
            raise WriteViolation(f"bank {b.name}: loaded arrays do not match the sealing digest")
        return b


@dataclasses.dataclass
class WriteMask:
    """masks[leaf] = bool array (True = writable); a leaf absent from masks is fully writable unless it is listed in
    `immutable` (then never writable)."""

    masks: dict = dataclasses.field(default_factory=dict)
    immutable: set = dataclasses.field(default_factory=set)

    def writable(self, name: str, shape) -> np.ndarray:
        if name in self.immutable:
            return np.zeros(shape, bool)
        m = self.masks.get(name)
        return np.ones(shape, bool) if m is None else np.broadcast_to(np.asarray(m, bool), shape)

    def protect(self, name: str, idx, shape) -> None:
        """Mark entries `idx` (numpy index) of leaf `name` as protected (not writable)."""
        m = np.array(self.writable(name, shape), copy=True)
        m[idx] = False
        self.masks[name] = m

    def to_state(self) -> dict:
        return {"masks": {k: np.asarray(v, bool) for k, v in self.masks.items()}, "immutable": sorted(self.immutable)}

    @staticmethod
    def from_state(sd: Mapping) -> "WriteMask":
        return WriteMask({k: np.asarray(v, bool) for k, v in sd["masks"].items()}, set(sd["immutable"]))


class CommittedState:
    """Committed learner state with write masks. Leaves are numpy arrays (float or int)."""

    def __init__(self, leaves: Mapping[str, np.ndarray], mask: Optional[WriteMask] = None, policy: str = "restore"):
        if policy not in ("restore", "raise"):
            raise ValueError(policy)
        self._s = {k: np.array(v, copy=True) for k, v in leaves.items()}
        for v in self._s.values():
            v.setflags(write=False)
        self.mask = mask or WriteMask()
        self.policy = policy
        self.log: list = []
        self.version = 0

    def __getitem__(self, k: str) -> np.ndarray:
        return self._s[k]

    def leaves(self) -> dict:
        return dict(self._s)

    def candidate(self) -> dict:
        """A writable deep copy for any write path to modify."""
        return {k: np.array(v, copy=True) for k, v in self._s.items()}

    def commit(self, cand: Mapping[str, np.ndarray]) -> dict:
        """Commit a candidate. Returns a record {version, attempted: {leaf: (n_entries, energy)}}."""
        if set(cand) != set(self._s):
            raise WriteViolation(f"candidate leaf set differs: {sorted(set(cand) ^ set(self._s))}")
        attempted = {}
        new = {}
        for k, old in self._s.items():
            c = np.asarray(cand[k])
            if c.shape != old.shape or c.dtype != old.dtype:
                raise WriteViolation(f"leaf {k}: shape/dtype change {old.shape}/{old.dtype} -> {c.shape}/{c.dtype}")
            w = self.mask.writable(k, old.shape)
            prot = ~w
            if prot.any():
                diff = (c.view(np.uint8).reshape(c.shape + (-1,)) != old.view(np.uint8).reshape(old.shape + (-1,))
                        ).any(-1) & prot
                if diff.any():
                    d = (c.astype(np.float64) - old.astype(np.float64))[diff] if c.dtype.kind == "f" else diff
                    attempted[k] = (int(diff.sum()), float(np.sum(np.square(d))) if c.dtype.kind == "f" else None)
                    if self.policy == "raise":
                        raise WriteViolation(f"leaf {k}: {int(diff.sum())} protected entries written")
            n = np.where(w, c, old) if prot.any() else np.array(c, copy=True)
            n = np.array(n, dtype=old.dtype, copy=True)
            n.setflags(write=False)
            new[k] = n
        self._s = new
        self.version += 1
        rec = {"version": self.version, "attempted": attempted}
        if attempted:
            self.log.append(rec)
        return rec

    def protected_digest(self) -> str:
        """Digest of every protected entry (immutable leaves fully, masked leaves at their protected entries)."""
        import hashlib
        h = hashlib.sha256()
        for k in sorted(self._s):
            v = self._s[k]
            w = self.mask.writable(k, v.shape)
            if (~w).any():
                h.update(k.encode())
                h.update(np.ascontiguousarray(v[~w]).tobytes())
                h.update(np.packbits(~w).tobytes())
        return h.hexdigest()


class TorchCommitGuard:
    """Enforce protected entries of torch parameters AND buffers after every optimiser step / EMA update / forward
    with running statistics. Usage:

        g = TorchCommitGuard(model, {"0.weight": mask_bool_tensor_or_None (None = whole leaf protected)}, opt)
        g.before()            # snapshot protected entries
        ... any write path: loss.backward(); opt.step(); ema.update(); model(x) in train mode ...
        rec = g.after()       # restore protected entries (params, buffers, optimiser moments); returns what was undone
    """

    def __init__(self, model: Any, protected: Mapping[str, Any], optimizer: Any = None):
        import torch
        self.torch = torch
        self.model, self.opt = model, optimizer
        self.named = dict(model.named_parameters())
        self.named.update(dict(model.named_buffers()))
        self.prot = {}
        for k, m in protected.items():
            if k not in self.named:
                raise KeyError(k)
            t = self.named[k]
            self.prot[k] = torch.ones_like(t, dtype=torch.bool) if m is None else torch.as_tensor(m, dtype=torch.bool)
        self._snap = None
        self.log: list = []

    def before(self) -> None:
        self._snap = {k: self.named[k].detach().clone() for k in self.prot}

    def after(self) -> dict:
        torch = self.torch
        undone = {}
        with torch.no_grad():
            for k, m in self.prot.items():
                cur, old = self.named[k], self._snap[k]
                diff = (cur != old) & m
                if bool(diff.any()):
                    undone[k] = (int(diff.sum()), float(((cur - old)[diff].double() ** 2).sum()))
                    cur.copy_(torch.where(m, old, cur))
                if self.opt is not None and k in dict(self.model.named_parameters()):
                    st = self.opt.state.get(self.named[k], {})
                    for sk, sv in st.items():          # moments of protected entries are zeroed: no stale momentum
                        if torch.is_tensor(sv) and sv.shape == cur.shape:
                            sv.copy_(torch.where(m, torch.zeros_like(sv), sv))
        if undone:
            self.log.append(undone)
        return undone


def deepcopy_state(x: Any) -> Any:
    return copy.deepcopy(x)
