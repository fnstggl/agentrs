"""Unified transactional learning operator (DIRECTIVE Part 6 item 3; Part 5 §30 Stage D).

Every write to persistent learned state passes through ONE path:

    verify_sealed  ->  snapshot  ->  pre-validators (may veto: nothing is proposed)  ->  propose (the pathway's real
    code: real AdamW with its decay, bias correction and step counts; analytic update; EMA; load ...)  ->  diff
    (which state entries changed)  ->  validate (declared write set, protected set, finiteness, pathway validators)
    ->  commit (re-seal + audit log entry)  |  rollback (restore parameters, buffers, optimiser moments and step
    counts, auxiliary learned state and RNG states bitwise; re-seal; audit log entry)

State covered (``StateRegistry``):
    param:<module>.<name>      every parameter of every registered module (resolved by name at every access, so a
                               replaced tensor object is seen too)
    buffer:<module>.<name>     every buffer, persistent or not (CAM's KindNormaliser scale, DecisionTrunk b_mean ...)
    opt:<optimiser>            optimiser state per parameter name (exp_avg, exp_avg_sq, step) + hyper-parameters
    aux:<name>                 any other learned state with get/set functions (fast Bayesian state, analytic head
                               statistics, schedules / counters, anchors ...)
    rng:<name>                 torch / python / numpy generators (restored on rollback; sealed ones are also checked)

Bypass detection: after every commit or rollback the operator stores a digest (sha256 of the raw bytes) of every
entry. ``verify_sealed`` (called at the start of every transaction, by ``guard`` blocks and before every export)
recomputes them; any entry that changed outside a transaction, any entry that appeared or disappeared, raises
``BypassError`` naming the entries. Within a transaction, changes outside the pathway's declared write set raise
``UndeclaredWriteError`` (after rollback); changes to a protected entry raise ``ProtectedWriteError`` (after
rollback) — the dynamic form of RET-G's INV, W(u) ∩ Cl(P) = ∅ (theory/RETENTION_GUARANTEES.md Cor. 1.1).

The audit log is hash-chained (each entry carries the sha256 of the previous one), so a removed or edited entry is
detectable (``verify_log``).
"""
from __future__ import annotations

import collections
import copy
import fnmatch
import hashlib
import json
import math
import os
import random
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor, nn


class OperatorError(RuntimeError):
    pass


class BypassError(OperatorError):
    """Persistent learned state changed outside the learning operator."""

    def __init__(self, where: str, changed: Sequence[str], added: Sequence[str] = (), removed: Sequence[str] = ()):
        self.where, self.changed, self.added, self.removed = where, list(changed), list(added), list(removed)
        msg = f"state written outside the learning operator (detected {where}): {len(self.changed)} changed"
        if self.added or self.removed:
            msg += f", {len(self.added)} added, {len(self.removed)} removed"
        msg += ": " + ", ".join((list(self.changed) + list(self.added) + list(self.removed))[:8])
        super().__init__(msg)


class UndeclaredWriteError(OperatorError):
    pass


class ProtectedWriteError(OperatorError):
    pass


# =====================================================================================================================
# Hashing
# =====================================================================================================================
def tensor_digest(t: Tensor) -> str:
    t = t.detach()
    if t.device.type != "cpu":
        t = t.cpu()
    t = t.contiguous()
    h = hashlib.sha256(f"{t.dtype}|{tuple(t.shape)}|".encode())
    if t.numel():
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def obj_digest(o: Any) -> str:
    """Canonical digest of a nested state (dicts / lists / tuples / tensors / arrays / scalars)."""
    h = hashlib.sha256()

    def rec(x: Any) -> None:
        if isinstance(x, Tensor):
            h.update(b"T" + tensor_digest(x).encode())
        elif isinstance(x, np.ndarray):
            a = np.ascontiguousarray(x)
            h.update(f"A{a.dtype.str}{a.shape}".encode())
            h.update(a.tobytes())
        elif isinstance(x, dict):
            h.update(b"{")
            for k in sorted(x, key=lambda k: repr(k)):
                h.update(repr(k).encode() + b":")
                rec(x[k])
            h.update(b"}")
        elif isinstance(x, (list, tuple)):
            h.update(b"[" if isinstance(x, list) else b"(")
            for v in x:
                rec(v)
            h.update(b"]")
        elif isinstance(x, float):
            h.update(b"f" + x.hex().encode())
        elif isinstance(x, (np.floating,)):
            h.update(b"f" + float(x).hex().encode())
        else:
            h.update(b"r" + repr(x).encode())

    rec(o)
    return h.hexdigest()


def primitive_view(o: Any, depth: int = 0) -> Any:
    """Recursive primitive view of an arbitrary object (attributes included) for hashing."""
    if depth > 12:
        return repr(type(o))
    if isinstance(o, (Tensor, np.ndarray, str, int, float, bool, type(None), np.floating, np.integer)):
        return o
    if isinstance(o, random.Random):
        return ("Random", o.getstate())
    if isinstance(o, torch.Generator):
        return ("Generator", o.get_state())
    if isinstance(o, dict):
        return {repr(k): primitive_view(v, depth + 1) for k, v in o.items()}
    if isinstance(o, (list, tuple, set, frozenset)):
        seq = sorted(o, key=repr) if isinstance(o, (set, frozenset)) else o
        return [primitive_view(v, depth + 1) for v in seq]
    if hasattr(o, "__dict__"):
        return {"__cls__": type(o).__name__, **{k: primitive_view(v, depth + 1) for k, v in sorted(vars(o).items())}}
    return repr(o)


def clone_tree(o: Any) -> Any:
    if isinstance(o, Tensor):
        return o.detach().clone()
    if isinstance(o, np.ndarray):
        return o.copy()
    if isinstance(o, dict):
        return {k: clone_tree(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clone_tree(v) for v in o]
    if isinstance(o, tuple):
        return tuple(clone_tree(v) for v in o)
    return copy.deepcopy(o)


# =====================================================================================================================
# RNG adapters
# =====================================================================================================================
def _rng_get(obj: Any) -> Any:
    if obj == "torch":
        return torch.get_rng_state().clone()
    if obj == "python":
        return random.getstate()
    if obj == "numpy":
        return np.random.get_state()
    if isinstance(obj, torch.Generator):
        return obj.get_state().clone()
    if isinstance(obj, random.Random):
        return obj.getstate()
    if isinstance(obj, np.random.Generator):
        return copy.deepcopy(obj.bit_generator.state)
    raise TypeError(f"unsupported RNG {type(obj).__name__}")


def _rng_set(obj: Any, st: Any) -> None:
    if obj == "torch":
        torch.set_rng_state(st.clone())
    elif obj == "python":
        random.setstate(st)
    elif obj == "numpy":
        np.random.set_state(st)
    elif isinstance(obj, torch.Generator):
        obj.set_state(st.clone())
    elif isinstance(obj, random.Random):
        obj.setstate(st)
    elif isinstance(obj, np.random.Generator):
        obj.bit_generator.state = copy.deepcopy(st)
    else:
        raise TypeError(f"unsupported RNG {type(obj).__name__}")


def rng_to_saveable(st: Any) -> Any:
    """Python random state (version, tuple of ints, gauss) -> list form usable by clr.verify.save_state."""
    if isinstance(st, tuple) and len(st) == 3 and isinstance(st[1], tuple):
        return {"python_random": [st[0], list(st[1]), st[2]]}
    if isinstance(st, tuple) and len(st) == 5 and isinstance(st[0], str):        # numpy legacy state
        return {"numpy_legacy": [st[0], st[1], int(st[2]), int(st[3]), float(st[4])]}
    return st


def rng_from_saveable(st: Any) -> Any:
    if isinstance(st, dict) and "python_random" in st:
        v = st["python_random"]
        return (int(v[0]), tuple(int(x) for x in v[1]), v[2])
    if isinstance(st, dict) and "numpy_legacy" in st:
        v = st["numpy_legacy"]
        return (v[0], np.asarray(v[1], dtype=np.uint32), int(v[2]), int(v[3]), float(v[4]))
    return st


# =====================================================================================================================
# State registry
# =====================================================================================================================
@dataclass
class AuxEntry:
    get: Callable[[], Any]
    set: Callable[[Any], None]
    sealed: bool = True
    digest: Optional[Callable[[], Any]] = None      # a primitive view for hashing (objects whose repr hides state)


class StateRegistry:
    def __init__(self) -> None:
        self.modules: Dict[str, Callable[[], nn.Module]] = {}
        self.optimizers: Dict[str, Callable[[], torch.optim.Optimizer]] = {}
        self.aux: Dict[str, AuxEntry] = {}
        self.rngs: Dict[str, Tuple[Any, bool]] = {}

    # registration ---------------------------------------------------------------------------------------------------
    def add_module(self, prefix: str, module: Any) -> None:
        self.modules[prefix] = module if callable(module) and not isinstance(module, nn.Module) else (lambda m=module: m)

    def add_optimizer(self, name: str, opt: Any) -> None:
        self.optimizers[name] = opt if callable(opt) and not isinstance(opt, torch.optim.Optimizer) else (lambda o=opt: o)

    def add_aux(self, name: str, get: Callable[[], Any], set: Callable[[Any], None], sealed: bool = True,
                digest: Optional[Callable[[], Any]] = None) -> None:
        self.aux[name] = AuxEntry(get, set, sealed, digest)

    def add_rng(self, name: str, obj: Any, sealed: bool = True) -> None:
        self.rngs[name] = (obj, sealed)

    # resolution -----------------------------------------------------------------------------------------------------
    def named_params(self) -> Dict[str, Tensor]:
        out: Dict[str, Tensor] = {}
        for pre, get in self.modules.items():
            for n, p in get().named_parameters():
                out[f"param:{pre}.{n}"] = p
        return out

    def named_buffers(self) -> Dict[str, Tensor]:
        out: Dict[str, Tensor] = {}
        for pre, get in self.modules.items():
            for n, b in get().named_buffers():
                out[f"buffer:{pre}.{n}"] = b
        return out

    def param_names_by_id(self) -> Dict[int, str]:
        return {id(p): k[len("param:"):] for k, p in self.named_params().items()}

    def opt_state(self, name: str) -> Dict[str, Any]:
        """{"state": {param name: {k: tensor/val}}, "groups": [hyper-parameters], "group_params": [[names]]}"""
        opt = self.optimizers[name]()
        names = self.param_names_by_id()
        st: Dict[str, Any] = {}
        for p, s in opt.state.items():
            if id(p) not in names:
                raise OperatorError(f"optimiser {name} holds state for an unregistered parameter")
            st[names[id(p)]] = {k: v for k, v in s.items()}
        groups = [{k: v for k, v in g.items() if k != "params"} for g in opt.param_groups]
        gparams = []
        for g in opt.param_groups:
            ids = []
            for p in g["params"]:
                if id(p) not in names:
                    raise OperatorError(f"optimiser {name} covers an unregistered parameter")
                ids.append(names[id(p)])
            gparams.append(ids)
        return {"state": st, "groups": groups, "group_params": gparams}

    def set_opt_state(self, name: str, snap: Dict[str, Any]) -> None:
        opt = self.optimizers[name]()
        params = {k[len("param:"):]: p for k, p in self.named_params().items()}
        cur_gp = [[self.param_names_by_id()[id(p)] for p in g["params"]] for g in opt.param_groups]
        if cur_gp != snap["group_params"]:
            raise OperatorError(f"optimiser {name}: parameter groups differ from the snapshot (structural change)")
        new = collections.defaultdict(dict)
        for pn, s in snap["state"].items():
            new[params[pn]] = {k: (v.detach().clone() if isinstance(v, Tensor) else copy.deepcopy(v)) for k, v in s.items()}
        opt.state = new
        for g, hs in zip(opt.param_groups, snap["groups"]):
            for k, v in hs.items():
                g[k] = copy.deepcopy(v)

    # digests ----------------------------------------------------------------------------------------------------------
    def digests(self, include_unsealed: bool = False) -> Dict[str, str]:
        d: Dict[str, str] = {}
        for k, t in self.named_params().items():
            d[k] = tensor_digest(t)
        for k, t in self.named_buffers().items():
            d[k] = tensor_digest(t)
        for name in self.optimizers:
            st = self.opt_state(name)
            for pn, s in st["state"].items():
                d[f"opt:{name}:{pn}"] = obj_digest(s)
            d[f"opt:{name}:hyper"] = obj_digest(st["groups"])
        for name, e in self.aux.items():
            if e.sealed or include_unsealed:
                d[f"aux:{name}"] = obj_digest(e.digest() if e.digest is not None else e.get())
        for name, (obj, sealed) in self.rngs.items():
            if sealed or include_unsealed:
                d[f"rng:{name}"] = obj_digest(_rng_get(obj))
        return d

    # snapshot / restore -------------------------------------------------------------------------------------------------
    def snapshot(self) -> Dict[str, Any]:
        return {"params": {k: t.detach().clone() for k, t in self.named_params().items()},
                "buffers": {k: t.detach().clone() for k, t in self.named_buffers().items()},
                "opt": {n: clone_tree(self.opt_state(n)) for n in self.optimizers},
                "aux": {n: clone_tree(e.get()) for n, e in self.aux.items()},
                "rng": {n: clone_tree(_rng_get(o)) for n, (o, _) in self.rngs.items()}}

    @torch.no_grad()
    def restore(self, snap: Dict[str, Any]) -> None:
        params, buffers = self.named_params(), self.named_buffers()
        if set(params) != set(snap["params"]) or set(buffers) != set(snap["buffers"]):
            raise OperatorError("structural change (parameters / buffers added or removed): cannot restore in place")
        for k, t in params.items():
            s = snap["params"][k]
            if t.shape != s.shape or t.dtype != s.dtype:
                raise OperatorError(f"{k}: shape / dtype changed")
            t.copy_(s)
        for k, t in buffers.items():
            s = snap["buffers"][k]
            if t.shape != s.shape or t.dtype != s.dtype:
                raise OperatorError(f"{k}: shape / dtype changed")
            t.copy_(s)
        for n, s in snap["opt"].items():
            self.set_opt_state(n, s)
        for n, s in snap["aux"].items():
            self.aux[n].set(clone_tree(s))
        for n, s in snap["rng"].items():
            _rng_set(self.rngs[n][0], s)


# =====================================================================================================================
# Pathways, validators, transactions
# =====================================================================================================================
@dataclass
class Verdict:
    ok: bool
    reason: str = ""
    info: Dict[str, Any] = field(default_factory=dict)


class Validator:
    """pre(op, tx) may veto before anything is proposed (return a Verdict with ok=False); post(op, tx) judges the
    proposed state. Both default to accepting."""
    name = "validator"

    def pre(self, op: "LearningOperator", tx: "Transaction") -> Optional[Verdict]:
        return None

    def post(self, op: "LearningOperator", tx: "Transaction") -> Verdict:
        return Verdict(True)


class FiniteValidator(Validator):
    name = "finite"

    def post(self, op, tx):
        params = op.registry.named_params()
        bad = [k for k in tx.changed if k in params and not bool(torch.isfinite(params[k]).all())]
        return Verdict(not bad, "non-finite parameters" if bad else "", {"bad": bad[:5]})


class FnValidator(Validator):
    """Wrap two callables (pre_fn(op, tx) -> Optional[Verdict], post_fn(op, tx) -> Verdict)."""

    def __init__(self, name: str, pre_fn: Optional[Callable] = None, post_fn: Optional[Callable] = None):
        self.name, self.pre_fn, self.post_fn = name, pre_fn, post_fn

    def pre(self, op, tx):
        return self.pre_fn(op, tx) if self.pre_fn else None

    def post(self, op, tx):
        return self.post_fn(op, tx) if self.post_fn else Verdict(True)


@dataclass
class Pathway:
    name: str
    write_set: Tuple[str, ...]
    validators: List[Validator] = field(default_factory=list)
    description: str = ""
    strict: bool = True                 # undeclared writes raise (after rollback) instead of a silent rejection

    def allows(self, key: str) -> bool:
        return any(fnmatch.fnmatchcase(key, pat) for pat in self.write_set)


@dataclass
class Transaction:
    seq: int
    pathway: Pathway
    context: Dict[str, Any] = field(default_factory=dict)
    evidence: Dict[str, Any] = field(default_factory=dict)
    result: Any = None
    changed: List[str] = field(default_factory=list)
    verdicts: Dict[str, Any] = field(default_factory=dict)
    veto: Optional[str] = None              # the pathway's own code may veto its proposal
    committed: bool = False
    skipped: bool = False
    reason: str = ""
    snapshot: Optional[Dict[str, Any]] = None
    scratch: Dict[str, Any] = field(default_factory=dict)   # validators' pre-state


class LearningOperator:
    def __init__(self, registry: StateRegistry, log_path: Optional[str] = None, *, keep_log: bool = True):
        self.registry = registry
        self.pathways: Dict[str, Pathway] = {}
        self.protected: List[str] = []
        self.log_path = log_path
        self.keep_log = keep_log
        self.log: List[Dict[str, Any]] = []
        self.prev_hash = "0" * 64
        self.seq = 0
        self._sealed: Optional[Dict[str, str]] = None
        self.in_tx = False
        self.stats = collections.Counter()
        self.seal()

    # ---------------------------------------------------------------------------------------------- declarations
    def declare(self, name: str, write_set: Sequence[str], validators: Sequence[Validator] = (),
                description: str = "", strict: bool = True) -> Pathway:
        pw = Pathway(name, tuple(write_set), list(validators), description, strict)
        clash = self._static_clash(pw)
        if clash:
            raise ProtectedWriteError(f"pathway {name!r} may write protected state (static check): {clash[:5]}")
        self.pathways[name] = pw
        return pw

    def protect(self, pattern: str) -> None:
        self.protected.append(pattern)
        for pw in self.pathways.values():
            clash = self._static_clash(pw)
            if clash:
                self.protected.pop()
                raise ProtectedWriteError(f"protecting {pattern!r} conflicts with pathway {pw.name!r}: {clash[:5]}")

    def is_protected(self, key: str) -> bool:
        return any(fnmatch.fnmatchcase(key, p) for p in self.protected)

    def _static_clash(self, pw: Pathway) -> List[str]:
        keys = list(self._sealed or self.registry.digests())
        return [k for k in keys if pw.allows(k) and self.is_protected(k)]

    # ---------------------------------------------------------------------------------------------- sealing
    def seal(self) -> None:
        self._sealed = self.registry.digests()

    def diff(self, a: Dict[str, str], b: Dict[str, str]) -> Tuple[List[str], List[str], List[str]]:
        """(changed, added, removed). Optimiser-state entries are created lazily by the first step (and dropped by
        ``state.clear()``): their appearance / disappearance is a value change, not a structural one."""
        changed = [k for k in a.keys() & b.keys() if a[k] != b[k]]
        added = sorted(b.keys() - a.keys())
        removed = sorted(a.keys() - b.keys())
        changed += [k for k in added + removed if k.startswith("opt:")]
        added = [k for k in added if not k.startswith("opt:")]
        removed = [k for k in removed if not k.startswith("opt:")]
        return sorted(changed), added, removed

    def verify_sealed(self, where: str = "check") -> None:
        cur = self.registry.digests()
        changed, added, removed = self.diff(self._sealed, cur)
        if changed or added or removed:
            self.stats["bypass_detected"] += 1
            self._append({"event": "bypass_detected", "where": where, "changed": changed[:200],
                          "added": added[:50], "removed": removed[:50], "n_changed": len(changed)})
            raise BypassError(where, changed, added, removed)

    @contextmanager
    def guard(self, where: str = "guarded block"):
        """A block that must not write learned state (evaluation, validation, logging)."""
        self.verify_sealed(f"before {where}")
        yield
        self.verify_sealed(f"after {where}")

    def adopt(self, reason: str) -> List[str]:
        """Explicitly accept the current state as the new sealed state (logged). Used only for the structural
        registration of new modules; never for parameter values."""
        cur = self.registry.digests()
        changed, added, removed = self.diff(self._sealed, cur)
        self._append({"event": "adopt", "reason": reason, "changed": changed[:200], "added": added[:200],
                      "removed": removed[:200]})
        self._sealed = cur
        return changed + added + removed

    # ---------------------------------------------------------------------------------------------- transactions
    def apply(self, pathway: str, fn: Callable[..., Any], *args: Any, evidence: Optional[Dict[str, Any]] = None,
              context: Optional[Dict[str, Any]] = None, **kw: Any) -> Transaction:
        if self.in_tx:
            raise OperatorError("nested learning transactions are not allowed")
        if pathway not in self.pathways:
            raise OperatorError(f"undeclared pathway {pathway!r}")
        pw = self.pathways[pathway]
        self.verify_sealed(f"before {pathway}")
        self.seq += 1
        tx = Transaction(self.seq, pw, dict(context or {}), dict(evidence or {}))
        t0 = time.perf_counter()
        before = self._sealed
        tx.snapshot = self.registry.snapshot()
        self.in_tx = True
        try:
            for v in [FiniteValidator()] + pw.validators:
                vd = v.pre(self, tx)
                if vd is not None and not vd.ok:
                    tx.verdicts[v.name] = {"ok": False, "reason": vd.reason, **vd.info}
                    tx.skipped, tx.reason = True, f"{v.name}: {vd.reason}"
                    break
                if vd is not None:
                    tx.verdicts[v.name] = {"ok": True, **vd.info}
            if not tx.skipped:
                try:
                    tx.result = fn(*args, **kw)
                except BaseException as e:
                    self.registry.restore(tx.snapshot)
                    self.seal()
                    self.stats["error_rollback"] += 1
                    self._entry(tx, before, self._sealed, "error", f"{type(e).__name__}: {e}"[:300], t0)
                    raise
            after = self.registry.digests()
            changed, added, removed = self.diff(before, after)
            tx.changed = changed
            if added or removed:                  # cannot be undone in place: fail loudly, leave the seal stale
                self._entry(tx, before, after, "structural_error", f"added {added[:3]} removed {removed[:3]}", t0)
                raise OperatorError(f"pathway {pathway} changed the state structure ({added[:3]} {removed[:3]}); "
                                    "use adopt() for structural registration")
            if tx.skipped and changed:           # a vetoed proposal must not have written anything
                raise OperatorError(f"{pathway}: state changed although the proposal was vetoed")
            protected_hit = [k for k in changed if self.is_protected(k)]
            undeclared = [k for k in changed if not pw.allows(k)]
            fail: Optional[Tuple[str, type]] = None
            if protected_hit:
                fail = (f"protected state written: {protected_hit[:5]}", ProtectedWriteError)
            elif undeclared:
                fail = (f"undeclared writes: {undeclared[:5]} (+{max(0, len(undeclared) - 5)})", UndeclaredWriteError)
            if fail is None and not tx.skipped:
                for v in [FiniteValidator()] + pw.validators:
                    vd = v.post(self, tx)
                    tx.verdicts[v.name] = {**tx.verdicts.get(v.name, {}), "post_ok": vd.ok, "post_reason": vd.reason,
                                           **{f"post_{k}": x for k, x in vd.info.items()}}
                    if not vd.ok:
                        fail = (f"{v.name}: {vd.reason}", None)
                        break
                if fail is None and tx.veto:
                    fail = (f"vetoed by pathway: {tx.veto}", None)
            if tx.skipped:
                self.stats["skipped"] += 1
                self.stats[f"skipped:{pathway}"] += 1
                self._entry(tx, before, before, "skipped", tx.reason, t0)
                return tx
            if fail is not None:
                self.registry.restore(tx.snapshot)
                self.seal()
                if self._sealed != before:
                    raise OperatorError("rollback did not restore the sealed state bitwise")   # never expected
                tx.reason = fail[0]
                self.stats["rolled_back"] += 1
                self.stats[f"rolled_back:{pathway}"] += 1
                self._entry(tx, before, self._sealed, "rolled_back", fail[0], t0)
                if fail[1] is not None and (pw.strict or fail[1] is ProtectedWriteError):
                    raise fail[1](f"{pathway}: {fail[0]}")
                return tx
            self._sealed = after
            tx.committed = True
            self.stats["committed"] += 1
            self.stats[f"committed:{pathway}"] += 1
            self._entry(tx, before, after, "committed", "", t0)
            return tx
        finally:
            self.in_tx = False
            tx.snapshot = None if tx.committed or tx.skipped else tx.snapshot

    # ---------------------------------------------------------------------------------------------- full state export
    def export_state(self) -> Dict[str, Any]:
        """Everything the registry covers (incl. non-persistent buffers, optimiser moments, RNG states), plus the
        audit-log head; verify_sealed first so that no bypassed state is ever persisted."""
        self.verify_sealed("before export")
        snap = self.registry.snapshot()
        snap["rng"] = {k: rng_to_saveable(v) for k, v in snap["rng"].items()}
        snap["meta"] = {"log_head": self.prev_hash, "seq": self.seq, "sealed_digest": obj_digest(self._sealed)}
        return snap

    def import_snapshot(self, snap: Dict[str, Any]) -> None:
        """Restore a full exported state in place (to be called inside a declared load pathway)."""
        s = dict(snap)
        s["rng"] = {k: rng_from_saveable(v) for k, v in snap["rng"].items()}
        self.registry.restore({k: s[k] for k in ("params", "buffers", "opt", "aux", "rng")})

    # ---------------------------------------------------------------------------------------------- audit log
    def _delta_norms(self, tx: Transaction) -> Dict[str, float]:
        if tx.snapshot is None:
            return {}
        params = self.registry.named_params()
        out: Dict[str, float] = collections.defaultdict(float)
        for k in tx.changed:
            if k in params and k in tx.snapshot["params"]:
                grp = k[len("param:"):].split(".")[0]
                out[grp] += float((params[k].detach().double() - tx.snapshot["params"][k].double()).pow(2).sum())
        return {k: math.sqrt(v) for k, v in out.items()}

    def _entry(self, tx: Transaction, before: Dict[str, str], after: Dict[str, str], status: str, reason: str,
               t0: float) -> None:
        e = {"event": "transaction", "seq": tx.seq, "pathway": tx.pathway.name, "status": status, "reason": reason,
             "n_changed": len(tx.changed), "changed_groups": sorted({k.split(":")[0] + ":" + k.split(":", 1)[1].split(".")[0]
                                                                    for k in tx.changed}),
             "delta_l2": self._delta_norms(tx) if status == "committed" else {},
             "evidence": _jsonable(tx.evidence), "context": _jsonable(tx.context),
             "verdicts": _jsonable(tx.verdicts), "state_before": obj_digest(before), "state_after": obj_digest(after),
             "seconds": round(time.perf_counter() - t0, 6)}
        self._append(e)

    def _append(self, e: Dict[str, Any]) -> None:
        e = dict(e)
        e["ts"] = time.time()
        e["prev"] = self.prev_hash
        body = json.dumps(e, sort_keys=True, default=str)
        e["hash"] = hashlib.sha256(body.encode()).hexdigest()
        self.prev_hash = e["hash"]
        if self.keep_log:
            self.log.append(e)
        if self.log_path:
            with open(self.log_path, "a") as f:
                f.write(json.dumps(e, sort_keys=True, default=str) + "\n")


def verify_log(entries: Sequence[Dict[str, Any]], start: str = "0" * 64) -> Tuple[bool, int]:
    """Check the hash chain. Returns (ok, index of the first bad entry or len)."""
    prev = start
    for i, e in enumerate(entries):
        e2 = {k: v for k, v in e.items() if k != "hash"}
        if e2.get("prev") != prev:
            return False, i
        h = hashlib.sha256(json.dumps(e2, sort_keys=True, default=str).encode()).hexdigest()
        if h != e.get("hash"):
            return False, i
        prev = h
    return True, len(entries)


def _jsonable(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, Tensor):
        return float(o) if o.numel() == 1 else f"<tensor {tuple(o.shape)}>"
    if isinstance(o, np.ndarray):
        return float(o) if o.size == 1 else f"<array {o.shape}>"
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return str(o)
    if isinstance(o, (str, int, float, bool)) or o is None:
        return o
    return repr(o)[:200]
