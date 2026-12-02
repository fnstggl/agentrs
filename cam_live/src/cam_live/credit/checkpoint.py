"""cam_live.credit.checkpoint — atomic checkpoints, tolerant loading, weights-only export, promotion and rollback
(spec 10.3, 10.4, 15.2; manifest CL-05, CL-06).

Layout of a checkpoint root::

    <root>/ckpt_000007_ab12cd34/      one complete checkpoint (the directory appears by a single rename)
        MANIFEST.json                 written last: file list with sha256, architecture signature, versions
        weights/<group>.safetensors   trainable tensors by parameter group (``nn.api.GROUPS``)
        optim/<name>.pt               optimizer state keyed by *parameter name*
        fast_state.pt  lifetime.pt    fast adaptive state and lifetime context
        rng.pt                        python / numpy / torch (CPU and CUDA) generator states
        state.json                    current task, replay sampler indices, pending-outcome pointer and the
                                      pending outcome queries themselves, experiment records, schedules,
                                      authorization-config hash, model / reward versions
    <root>/LATEST  <root>/PROMOTED    pointer files (a convenience: validity is decided by scanning)
    <root>/promotions.jsonl           promotion / refusal / rollback log with the metrics that decided them

Guarantees:

* **Atomic.** Everything is written into ``.tmp-*``, fsynced, then renamed. A process killed at any point leaves
  either the previous checkpoints only, or the previous checkpoints plus the complete new one; :func:`recover`
  removes debris and repairs the pointers. The previous checkpoint is always kept.
* **Nothing lives only on the GPU.** Every tensor is moved to the CPU and written to disk.
* **Tolerant, reported loading.** Weights and optimizer state are matched by parameter name. Parameters that are
  new in the model (an added head) keep their initial values and are *listed* in the load report; nothing is
  skipped silently and nothing breaks because a module was added.
* **Weights-only export** contains neural parameters and fixed configuration and nothing else (no optimizer, no
  fast state, no experience, no task, no RNG): the artefact used for transfer evaluation in a fresh process.
* **Promotion** needs independent validation and retention metrics supplied by the caller; rollback returns to the
  last promoted checkpoint.
"""
from __future__ import annotations

import collections
import dataclasses
import hashlib
import json
import math
import os
import random
import shutil
import uuid
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import Tensor, nn

from ..contracts import Clock, WallClock
from ._fs import atomic_write_bytes, fsync_dir, fsync_file, fsync_tree, sha256_file

FORMAT_VERSION = 1
EXPORT_FORMAT = "cam_live.weights_only.v1"
MANIFEST = "MANIFEST.json"
GROUP_SEP = "::"
BUFFER_GROUP = "buffers"
FROZEN_GROUP = "backbone_frozen"
#: test seam: called with the name of each durability step (a subprocess test makes it kill the process there)
FAULT_HOOK: Optional[Callable[[str], None]] = None


def _fault(point: str) -> None:
    if FAULT_HOOK is not None:
        FAULT_HOOK(point)


class CheckpointError(RuntimeError):
    pass


class CheckpointMismatch(CheckpointError):
    """Strict loading found missing / unexpected / mismatched tensors. ``report`` has the details."""

    def __init__(self, msg: str, report: "LoadReport"):
        super().__init__(msg)
        self.report = report


# ------------------------------------------------------------------------------------------------ state
@dataclass
class CheckpointState:
    """Everything a restart needs (spec 15.2). Tensors may live on any device; they are saved from the CPU."""
    weights: Dict[str, Dict[str, Tensor]] = field(default_factory=dict)      # group -> parameter name -> tensor
    optimizers: Dict[str, Dict[str, Any]] = field(default_factory=dict)      # name -> ``optimizer_state(...)``
    fast_state: Any = None                   # fast adaptive state m_t (nested tensors / numbers)
    lifetime_context: Any = None             # recurrent lifetime summary of the reward generator
    current_task: Optional[Dict[str, Any]] = None
    replay_state: Dict[str, Any] = field(default_factory=dict)               # replay sampler indices
    pending_pointer: Dict[str, Any] = field(default_factory=dict)            # where the pending-outcome queue lives
    schedules: Dict[str, Any] = field(default_factory=dict)                  # learning-schedule counters
    rng: Dict[str, Any] = field(default_factory=dict)
    auth_config_hash: str = ""
    model_version: str = ""
    reward_version: str = ""
    arch_signature: Dict[str, Any] = field(default_factory=dict)
    extra: Dict[str, Any] = field(default_factory=dict)                      # JSON-native
    aux_state: Any = None                    # nested tensors / numbers owned by loss providers (e.g. retention anchors)
    experiments: List[Dict[str, Any]] = field(default_factory=list)          # experiment records (ExperimentRecord)
    pending_outcomes: List[Dict[str, Any]] = field(default_factory=list)     # unresolved outcome queries (OutcomeQuery)


@dataclass
class CheckpointInfo:
    checkpoint_id: str
    seq: int
    path: str
    created_at: float = 0.0
    parent: str = ""
    notes: str = ""
    model_version: str = ""
    reward_version: str = ""
    group_hashes: Dict[str, str] = field(default_factory=dict)
    rollback_of: str = ""


@dataclass
class LoadReport:
    loaded: List[str] = field(default_factory=list)
    missing: List[str] = field(default_factory=list)          # in the model, not in the checkpoint (e.g. new heads)
    unexpected: List[str] = field(default_factory=list)       # in the checkpoint, not in the model
    mismatched: List[Tuple[str, Tuple[int, ...], Tuple[int, ...]]] = field(default_factory=list)   # name, saved, model

    @property
    def clean(self) -> bool:
        return not (self.missing or self.unexpected or self.mismatched)

    def summary(self) -> str:
        return (f"loaded {len(self.loaded)}, missing {len(self.missing)} {self.missing[:4]}, unexpected "
                f"{len(self.unexpected)} {self.unexpected[:4]}, mismatched {len(self.mismatched)} {self.mismatched[:2]}")


# ------------------------------------------------------------------------------------------------ weights
def tensor_hash(tensors: Dict[str, Tensor]) -> str:
    """sha256 over names, dtypes, shapes and raw bytes (order independent)."""
    h = hashlib.sha256()
    for k in sorted(tensors):
        t = tensors[k].detach().cpu().contiguous()
        h.update(k.encode())
        h.update(str(t.dtype).encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes() if t.numel() else b"")
    return h.hexdigest()


def collect_weights(model: nn.Module, groups: Optional[Dict[str, Union[nn.Module, Iterable[nn.Parameter]]]] = None,
                    *, include_buffers: bool = True) -> Dict[str, Dict[str, Tensor]]:
    """Trainable tensors of ``model`` by group, on the CPU.

    * ``groups`` given: group name -> module or parameters (names are taken from ``model.named_parameters()``).
    * otherwise, a model with ``param_groups()`` (``nn.api.LatentModelAPI``) is grouped by it; the frozen backbone
      group and parameters without ``requires_grad`` are left out. A model with ``trainable_state()`` supplies the
      set of persistent tensors; those that are not parameters land in the ``buffers`` group.
    * otherwise everything trainable is one group ``"model"``.
    Persistent buffers of plain modules are saved in the ``buffers`` group when ``include_buffers``."""
    names = {id(p): n for n, p in model.named_parameters()}
    out: Dict[str, Dict[str, Tensor]] = {}

    def put(group: str, name: str, t: Tensor) -> None:
        out.setdefault(group, {})[name] = t.detach().cpu().contiguous().clone()

    if groups is None and hasattr(model, "param_groups"):
        raw = model.param_groups()
        groups = {g: ps for g, ps in raw.items() if g != FROZEN_GROUP}
    if groups is None:
        groups = {"model": list(model.parameters())}
    seen = set()
    for g, src in groups.items():
        params = src.parameters() if isinstance(src, nn.Module) else src
        for p in params:
            if id(p) in names and p.requires_grad and id(p) not in seen:
                put(g, names[id(p)], p)
                seen.add(id(p))
    grouped = {n for d in out.values() for n in d}
    if hasattr(model, "trainable_state"):
        for n, t in model.trainable_state().items():
            if n not in grouped:
                put(BUFFER_GROUP, n, t)
    elif include_buffers:
        persistent = set(model.state_dict().keys())
        for n, t in model.named_buffers():
            if n in persistent:
                put(BUFFER_GROUP, n, t)
    return out


def load_weights(model: nn.Module, weights: Dict[str, Dict[str, Tensor]], *, strict: bool = False) -> LoadReport:
    """Load grouped tensors into ``model`` by name. Tolerant by default: tensors the model has but the checkpoint
    lacks (newly added heads) keep their current values and are reported in ``missing``; tensors the model no longer
    has are reported in ``unexpected``; shape changes are reported in ``mismatched`` and not loaded. With
    ``strict=True`` any of those raises :class:`CheckpointMismatch`. A non-clean load also emits a warning."""
    flat: Dict[str, Tensor] = {}
    for d in weights.values():
        flat.update(d)
    target: Dict[str, Tensor] = {n: p for n, p in model.named_parameters() if p.requires_grad}
    persistent = set(model.state_dict().keys())
    buffers = {n: b for n, b in model.named_buffers() if n in persistent}
    rep = LoadReport()
    with torch.no_grad():
        for n, t in flat.items():
            dst = target.get(n, buffers.get(n))
            if dst is None:
                rep.unexpected.append(n)
            elif tuple(dst.shape) != tuple(t.shape):
                rep.mismatched.append((n, tuple(t.shape), tuple(dst.shape)))
            else:
                dst.copy_(t.to(device=dst.device, dtype=dst.dtype))
                rep.loaded.append(n)
    saved_buffers = BUFFER_GROUP in weights
    rep.missing = sorted(n for n in target if n not in flat) + \
        (sorted(n for n in buffers if n not in flat) if saved_buffers else [])
    if not rep.clean:
        if strict:
            raise CheckpointMismatch("checkpoint does not match the model: " + rep.summary(), rep)
        warnings.warn("tolerant checkpoint load: " + rep.summary(), stacklevel=2)
    return rep


# ------------------------------------------------------------------------------------------------ optimizers
def optimizer_state(optimizer: torch.optim.Optimizer, model: Union[nn.Module, Dict[str, nn.Parameter]]) -> Dict[str, Any]:
    """Optimizer state keyed by parameter *name*, so it survives a change of the parameter list."""
    named = dict(model.named_parameters()) if isinstance(model, nn.Module) else dict(model)
    names = {id(p): n for n, p in named.items()}
    groups, state = [], {}
    for g in optimizer.param_groups:
        hyper = {k: v for k, v in g.items() if k != "params" and isinstance(v, (int, float, bool, str, tuple, list, type(None)))}
        groups.append({"hyper": hyper, "params": [names.get(id(p), "") for p in g["params"]]})
        for p in g["params"]:
            if id(p) in names and p in optimizer.state:
                state[names[id(p)]] = {k: (v.detach().cpu().clone() if isinstance(v, Tensor) else v)
                                       for k, v in optimizer.state[p].items()}
    return {"class": type(optimizer).__name__, "groups": groups, "state": state}


def load_optimizer_state(optimizer: torch.optim.Optimizer, model: Union[nn.Module, Dict[str, nn.Parameter]],
                         saved: Dict[str, Any]) -> Dict[str, List[str]]:
    """Restore per-parameter optimizer state by name. Parameters without saved state (new heads) start fresh and
    are reported under ``fresh``; saved state of parameters that no longer exist under ``dropped``; hyperparameters
    are restored when the group structure is unchanged, otherwise the optimizer's own are kept (``hyper``)."""
    named = dict(model.named_parameters()) if isinstance(model, nn.Module) else dict(model)
    names = {id(p): n for n, p in named.items()}
    rep: Dict[str, List[str]] = {"restored": [], "fresh": [], "dropped": [], "mismatched": [], "hyper": []}
    if saved.get("class") and saved["class"] != type(optimizer).__name__:
        rep["hyper"].append(f"optimizer class changed {saved['class']} -> {type(optimizer).__name__}: state not restored")
        rep["fresh"] = [names.get(id(p), "") for g in optimizer.param_groups for p in g["params"]]
        return rep
    st = saved.get("state", {})
    known = {n for g in saved.get("groups", []) for n in g.get("params", [])}
    rep["unstepped"] = []
    present = set()
    for g in optimizer.param_groups:
        for p in g["params"]:
            n = names.get(id(p), "")
            present.add(n)
            s = st.get(n)
            if s is None:
                # no saved state: the parameter is new, or it had never been stepped when the checkpoint was taken.
                # Either way it must start clean (a rollback must not keep moments accumulated afterwards).
                optimizer.state.pop(p, None)
                (rep["unstepped"] if n in known else rep["fresh"]).append(n)
                continue
            if any(isinstance(v, Tensor) and v.dim() > 0 and tuple(v.shape) != tuple(p.shape) for v in s.values()):
                rep["mismatched"].append(n)
                continue
            optimizer.state[p] = {k: (v.clone().to(p.device) if isinstance(v, Tensor) else v) for k, v in s.items()}
            rep["restored"].append(n)
    rep["dropped"] = sorted(n for n in st if n not in present)
    sg = saved.get("groups", [])
    if len(sg) == len(optimizer.param_groups):
        for g, s in zip(optimizer.param_groups, sg):
            for k, v in s["hyper"].items():
                if k in g:
                    g[k] = tuple(v) if isinstance(g[k], tuple) and isinstance(v, list) else v
        rep["hyper"].append("restored")
    else:
        rep["hyper"].append(f"group structure changed ({len(sg)} -> {len(optimizer.param_groups)}): hyperparameters kept")
    if rep["fresh"] or rep["dropped"] or rep["mismatched"]:
        warnings.warn(f"tolerant optimizer load: fresh {rep['fresh'][:4]}, dropped {rep['dropped'][:4]}, "
                      f"mismatched {rep['mismatched'][:4]}", stacklevel=2)
    return rep


# ------------------------------------------------------------------------------------------------ RNG
def capture_rng(generators: Optional[Dict[str, torch.Generator]] = None) -> Dict[str, Any]:
    """States of python ``random``, numpy's global generator, torch CPU and every CUDA device, plus named
    ``torch.Generator`` objects."""
    name, keys, pos, has_gauss, cached = np.random.get_state()
    out: Dict[str, Any] = {
        "python": list(random.getstate()[1]) + [random.getstate()[2]],
        "python_version": random.getstate()[0],
        "numpy": {"name": name, "keys": torch.from_numpy(keys.astype(np.int64)), "pos": int(pos),
                  "has_gauss": int(has_gauss), "cached": float(cached)},
        "torch": torch.get_rng_state(),
        "cuda": [s.cpu() for s in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else [],
        "generators": {k: g.get_state() for k, g in (generators or {}).items()},
    }
    return out


def restore_rng(state: Dict[str, Any], generators: Optional[Dict[str, torch.Generator]] = None) -> None:
    if not state:
        return
    py = state["python"]
    random.setstate((state.get("python_version", 3), tuple(py[:-1]), py[-1]))
    n = state["numpy"]
    np.random.set_state((n["name"], n["keys"].numpy().astype(np.uint32), n["pos"], n["has_gauss"], n["cached"]))
    torch.set_rng_state(state["torch"])
    if state.get("cuda") and torch.cuda.is_available() and len(state["cuda"]) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all(state["cuda"])
    for k, g in (generators or {}).items():
        if k in state.get("generators", {}):
            g.set_state(state["generators"][k])


# ------------------------------------------------------------------------------------------------ files
def _to_cpu(obj: Any) -> Any:
    if isinstance(obj, Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_cpu(v) for v in obj)
    if isinstance(obj, np.ndarray):
        return torch.from_numpy(obj.copy())
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def _save_pt(obj: Any, path: str) -> None:
    with open(path, "wb") as fh:
        torch.save(_to_cpu(obj), fh)
        fh.flush()
        os.fsync(fh.fileno())


def _load_pt(path: str, map_location: Any = "cpu") -> Any:
    return torch.load(path, map_location=map_location, weights_only=True)


def _write_json(obj: Any, path: str) -> None:
    with open(path, "wb") as fh:
        fh.write(json.dumps(obj, indent=1, sort_keys=True).encode())
        fh.flush()
        os.fsync(fh.fileno())


def _seq_of(name: str) -> int:
    try:
        return int(name.split("_")[1])
    except (IndexError, ValueError):
        return -1


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _read_manifest(path: str) -> Optional[Dict[str, Any]]:
    try:
        with open(os.path.join(path, MANIFEST)) as fh:
            m = json.load(fh)
        return m if m.get("format") == FORMAT_VERSION and "files" in m else None
    except (OSError, ValueError):
        return None


def verify_checkpoint(path: str) -> List[str]:
    """Problems of a checkpoint directory ([] = complete and intact): manifest present, every file present with
    the recorded size and sha256."""
    m = _read_manifest(path)
    if m is None:
        return ["manifest missing or unreadable"]
    bad = []
    for rel, meta in m["files"].items():
        p = os.path.join(path, rel)
        if not os.path.isfile(p):
            bad.append(f"{rel}: missing")
        elif os.path.getsize(p) != meta["bytes"]:
            bad.append(f"{rel}: size {os.path.getsize(p)} != {meta['bytes']}")
        elif sha256_file(p) != meta["sha256"]:
            bad.append(f"{rel}: sha256 mismatch")
    return bad


def strip_optimizer_state(path: str) -> int:
    """Remove a checkpoint's optimizer state, keeping it a complete, verifiable checkpoint of everything else: the
    manifest is rewritten first (atomically) without the ``optim/`` files and with ``optimizer_state_pruned``, then
    the files are deleted (a crash in between leaves extra files, never a damaged checkpoint). Returns the bytes
    freed (0 when there was no optimizer state)."""
    m = _read_manifest(path)
    if m is None:
        return 0
    gone = {k: v for k, v in m["files"].items() if k.startswith("optim/")}
    if not gone:
        return 0
    m = dict(m)
    m["files"] = {k: v for k, v in m["files"].items() if not k.startswith("optim/")}
    m["optimizer_state_pruned"] = sorted(m.get("optimizers", []))
    m["optimizers"] = []
    atomic_write_bytes(os.path.join(path, MANIFEST), json.dumps(m, indent=1, sort_keys=True).encode())
    freed = 0
    for rel, meta in gone.items():
        f = os.path.join(path, rel)
        if os.path.isfile(f):
            freed += int(meta.get("bytes", 0))
            os.remove(f)
    if os.path.isdir(os.path.join(path, "optim")):
        fsync_dir(os.path.join(path, "optim"))
    return freed


def _info(path: str, m: Dict[str, Any]) -> CheckpointInfo:
    return CheckpointInfo(m["checkpoint_id"], int(m["seq"]), path, m.get("created_at", 0.0), m.get("parent", ""),
                          m.get("notes", ""), m.get("model_version", ""), m.get("reward_version", ""),
                          m.get("group_hashes", {}), m.get("rollback_of", ""))


def list_checkpoints(root: str) -> List[CheckpointInfo]:
    """Complete checkpoints (a readable manifest) under ``root``, oldest first. Contents are not re-hashed here."""
    out = []
    if not os.path.isdir(root):
        return out
    for name in os.listdir(root):
        p = os.path.join(root, name)
        if name.startswith("ckpt_") and os.path.isdir(p):
            m = _read_manifest(p)
            if m is not None:
                out.append(_info(p, m))
    return sorted(out, key=lambda i: i.seq)


def latest_valid(root: str, *, verify: bool = True) -> Optional[CheckpointInfo]:
    """The newest checkpoint that verifies; older ones are tried when the newest is damaged."""
    for info in reversed(list_checkpoints(root)):
        if not verify or not verify_checkpoint(info.path):
            return info
    return None


def recover(root: str) -> Dict[str, Any]:
    """Clean up after a crash: remove unfinished ``.tmp-*`` directories of dead processes and ``ckpt_*`` directories
    without a manifest, point LATEST at the newest intact checkpoint, and repair PROMOTED from the promotion log."""
    rep: Dict[str, Any] = {"removed": [], "corrupt": [], "latest": None, "promoted": None}
    if not os.path.isdir(root):
        return rep
    for name in os.listdir(root):
        p = os.path.join(root, name)
        if name.startswith(".tmp-") and os.path.isdir(p):
            try:
                pid = int(name.split("-")[1])
            except (IndexError, ValueError):
                pid = -1
            if pid == os.getpid() or not _pid_alive(pid):
                shutil.rmtree(p, ignore_errors=True)
                rep["removed"].append(name)
        elif name.startswith(".trash-") and os.path.isdir(p):
            shutil.rmtree(p, ignore_errors=True)
            rep["removed"].append(name)
        elif name.startswith("ckpt_") and os.path.isdir(p) and _read_manifest(p) is None:
            os.rename(p, os.path.join(root, "corrupt-" + name))        # kept for inspection, never loaded
            rep["corrupt"].append({"checkpoint_id": name, "problems": ["manifest missing or unreadable"]})
    for info in reversed(list_checkpoints(root)):
        bad = verify_checkpoint(info.path)
        if not bad:
            rep["latest"] = info.checkpoint_id
            break
        rep["corrupt"].append({"checkpoint_id": info.checkpoint_id, "problems": bad})
    if rep["latest"]:
        atomic_write_bytes(os.path.join(root, "LATEST"), rep["latest"].encode())
    existing = {i.checkpoint_id for i in list_checkpoints(root)}
    promoted = None
    for ev in _read_log(root):
        if ev.get("event") == "promote" and ev.get("promoted") and ev.get("checkpoint_id") in existing:
            promoted = ev["checkpoint_id"]
    if promoted:
        atomic_write_bytes(os.path.join(root, "PROMOTED"), promoted.encode())
        rep["promoted"] = promoted
    return rep


def _read_log(root: str) -> List[Dict[str, Any]]:
    p = os.path.join(root, "promotions.jsonl")
    out = []
    if os.path.exists(p):
        with open(p) as fh:
            for line in fh:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass                      # a torn last line after a crash
    return out


def _append_log(root: str, event: Dict[str, Any]) -> None:
    with open(os.path.join(root, "promotions.jsonl"), "a") as fh:
        fh.write(json.dumps(event, sort_keys=True, default=str) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


# ------------------------------------------------------------------------------------------------ save / load
def _write_checkpoint(root: str, state: CheckpointState, *, seq: int, name: Optional[str], parent: str, notes: str,
                      clock: Optional[Clock], rollback_of: str, init_from: Optional[Dict[str, Any]] = None
                      ) -> CheckpointInfo:
    """Write one checkpoint directory under ``root`` (temp directory -> fsync -> rename). ``name`` fixes the
    directory name; otherwise it is ``ckpt_<seq>_<content digest>``."""
    os.makedirs(root, exist_ok=True)
    tmp = os.path.join(root, f".tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}")
    os.makedirs(os.path.join(tmp, "weights"))
    os.makedirs(os.path.join(tmp, "optim"))
    group_hashes, n_params = {}, {}
    for g, tensors in state.weights.items():
        if not tensors:
            continue
        cpu = {k: v.detach().cpu().contiguous() for k, v in tensors.items()}
        p = os.path.join(tmp, "weights", f"{g}.safetensors")
        save_file(cpu, p, metadata={"group": g})
        fsync_file(p)
        group_hashes[g] = tensor_hash(cpu)
        n_params[g] = int(sum(v.numel() for v in cpu.values()))
    _fault("weights")
    for oname, st in state.optimizers.items():
        _save_pt(st, os.path.join(tmp, "optim", f"{oname}.pt"))
    _save_pt({"fast_state": state.fast_state}, os.path.join(tmp, "fast_state.pt"))
    _save_pt({"lifetime_context": state.lifetime_context}, os.path.join(tmp, "lifetime.pt"))
    _save_pt(state.rng, os.path.join(tmp, "rng.pt"))
    if state.aux_state is not None:
        _save_pt({"aux_state": state.aux_state}, os.path.join(tmp, "aux.pt"))
    _write_json({"current_task": state.current_task, "replay_state": state.replay_state,
                 "pending_pointer": state.pending_pointer, "schedules": state.schedules,
                 "auth_config_hash": state.auth_config_hash, "model_version": state.model_version,
                 "reward_version": state.reward_version, "arch_signature": state.arch_signature,
                 "extra": state.extra, "experiments": state.experiments,
                 "pending_outcomes": state.pending_outcomes}, os.path.join(tmp, "state.json"))
    _fault("files")
    files = {}
    for d, _dirs, fs in os.walk(tmp):
        for f in fs:
            p = os.path.join(d, f)
            files[os.path.relpath(p, tmp)] = {"sha256": sha256_file(p), "bytes": os.path.getsize(p)}
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()[:8]
    ckpt_id = name or f"ckpt_{seq:06d}_{digest}"
    man = {"format": FORMAT_VERSION, "checkpoint_id": ckpt_id, "seq": seq,
           "created_at": (clock or WallClock()).now(), "parent": parent, "notes": notes,
           "rollback_of": rollback_of, "files": files, "group_hashes": group_hashes, "n_params": n_params,
           "arch_signature": state.arch_signature, "model_version": state.model_version,
           "reward_version": state.reward_version, "auth_config_hash": state.auth_config_hash,
           "optimizers": sorted(state.optimizers)}
    if init_from:                                   # LL: the warm start this run's intellectual lifetime began from
        man["init_from"] = init_from
    _write_json(man, os.path.join(tmp, MANIFEST))
    fsync_tree(tmp)
    _fault("before_rename")
    final = os.path.join(root, ckpt_id)
    os.rename(tmp, final)
    fsync_dir(root)
    _fault("after_rename")
    atomic_write_bytes(os.path.join(root, "LATEST"), ckpt_id.encode())
    _fault("after_latest")
    return _info(final, _read_manifest(final))


def _next_seq(root: str) -> int:
    names = os.listdir(root) if os.path.isdir(root) else []
    return max([_seq_of(n) for n in names if n.startswith("ckpt_")] + [0]) + 1


def save_checkpoint(root: str, state: CheckpointState, *, parent: str = "", notes: str = "",
                    clock: Optional[Clock] = None, rollback_of: str = "") -> CheckpointInfo:
    """Write ``state`` as a new checkpoint ``<root>/ckpt_<seq>_<digest>`` atomically and return its info."""
    return _write_checkpoint(root, state, seq=_next_seq(root), name=None, parent=parent, notes=notes, clock=clock,
                             rollback_of=rollback_of)


def save_checkpoint_at(path: str, state: CheckpointState, *, parent: str = "", notes: str = "",
                       clock: Optional[Clock] = None, init_from: Optional[Dict[str, Any]] = None) -> CheckpointInfo:
    """Write ``state`` atomically as the checkpoint directory ``path`` (the caller chooses the name, e.g. the
    runtime's ``checkpoints/ckpt_00000007``). An existing complete checkpoint is never overwritten. ``init_from``:
    the warm-start provenance of the run (:func:`warm_provenance`), recorded in the manifest."""
    path = os.path.abspath(path.rstrip("/"))
    if os.path.exists(path):
        raise CheckpointError(f"{path} already exists; checkpoints are immutable")
    root, name = os.path.dirname(path), os.path.basename(path)
    seq = _seq_of(name) if name.startswith("ckpt_") and _seq_of(name) > 0 else _next_seq(root)
    return _write_checkpoint(root, state, seq=seq, name=name, parent=parent, notes=notes, clock=clock, rollback_of="",
                             init_from=init_from)


def _resolve(path_or_root: str, checkpoint_id: Optional[str], verify: bool) -> str:
    if os.path.isfile(os.path.join(path_or_root, MANIFEST)):
        path = path_or_root
    elif checkpoint_id:
        path = os.path.join(path_or_root, checkpoint_id)
    else:
        info = latest_valid(path_or_root, verify=verify)
        if info is None:
            raise CheckpointError(f"no intact checkpoint under {path_or_root}")
        return info.path
    if verify:
        bad = verify_checkpoint(path)
        if bad:
            raise CheckpointError(f"checkpoint {path} is damaged: {bad[:3]}")
    return path


def load_checkpoint(path_or_root: str, checkpoint_id: Optional[str] = None, *, map_location: Any = "cpu",
                    verify: bool = True) -> CheckpointState:
    """Load a checkpoint: a checkpoint directory, or a root (then ``checkpoint_id`` or the newest intact one)."""
    path = _resolve(path_or_root, checkpoint_id, verify)
    m = _read_manifest(path)
    if m is None:
        raise CheckpointError(f"{path} is not a complete checkpoint")
    with open(os.path.join(path, "state.json")) as fh:
        js = json.load(fh)
    st = CheckpointState(**{k: js[k] for k in ("current_task", "replay_state", "pending_pointer", "schedules",
                                               "auth_config_hash", "model_version", "reward_version",
                                               "arch_signature", "extra")})
    st.experiments = list(js.get("experiments") or [])            # absent in checkpoints written before DX
    st.pending_outcomes = list(js.get("pending_outcomes") or [])
    wdir = os.path.join(path, "weights")
    for f in sorted(os.listdir(wdir)):
        if f.endswith(".safetensors"):
            st.weights[f[:-len(".safetensors")]] = load_file(os.path.join(wdir, f), device=str(map_location))
    odir = os.path.join(path, "optim")
    for f in sorted(os.listdir(odir)) if os.path.isdir(odir) else []:
        if f.endswith(".pt"):
            st.optimizers[f[:-3]] = _load_pt(os.path.join(odir, f), map_location)
    st.fast_state = _load_pt(os.path.join(path, "fast_state.pt"), map_location)["fast_state"]
    st.lifetime_context = _load_pt(os.path.join(path, "lifetime.pt"), map_location)["lifetime_context"]
    st.rng = _load_pt(os.path.join(path, "rng.pt"), "cpu")
    if os.path.exists(os.path.join(path, "aux.pt")):
        st.aux_state = _load_pt(os.path.join(path, "aux.pt"), map_location)["aux_state"]
    st.extra = dict(st.extra or {})
    st.extra["checkpoint_id"] = m["checkpoint_id"]
    return st


def signature_differences(saved: Dict[str, Any], current: Dict[str, Any]) -> List[str]:
    """Keys whose values differ between two architecture signatures (reported on load, never ignored silently)."""
    return sorted(k for k in set(saved) | set(current) if saved.get(k) != current.get(k))


def capture_state(model: Optional[nn.Module] = None, optimizers: Optional[Dict[str, torch.optim.Optimizer]] = None, *,
                  groups: Optional[Dict[str, Any]] = None, store: Any = None,
                  generators: Optional[Dict[str, torch.Generator]] = None, **fields: Any) -> CheckpointState:
    """Assemble a :class:`CheckpointState` from live objects: grouped weights and architecture signature of
    ``model``, name-keyed optimizer states, RNG states, and the replay sampler indices / pending-outcome pointer of
    an experience ``store``. Remaining fields (fast_state, lifetime_context, current_task, schedules,
    auth_config_hash, model_version, reward_version, extra) are passed by keyword."""
    st = CheckpointState(**fields)
    if model is not None:
        st.weights = collect_weights(model, groups)
        if not st.arch_signature and hasattr(model, "arch_signature"):
            st.arch_signature = dict(model.arch_signature())
        for name, opt in (optimizers or {}).items():
            st.optimizers[name] = optimizer_state(opt, model)
    if store is not None:
        st.replay_state = store.state_dict()
        st.pending_pointer = store.pending_pointer()
        if hasattr(store, "experiments"):
            st.experiments = [json.loads(json.dumps(e.to_dict(), default=str)) for e in store.experiments()]
        if hasattr(store, "pending_all"):
            st.pending_outcomes = [json.loads(json.dumps(q.to_dict(), default=str)) for q in store.pending_all()]
    st.rng = capture_rng(generators)
    return st


def _restore_store_records(state: CheckpointState, store: Any) -> Dict[str, Any]:
    """Experiment records of the checkpoint that the store lacks are written back (a record the store holds is
    never replaced: experience is not rolled back); pending queries are checked against the store."""
    from ..contracts import ExperimentRecord
    rep: Dict[str, Any] = {"experiments_in_checkpoint": len(state.experiments), "experiments_restored": [],
                           "pending_in_checkpoint": len(state.pending_outcomes), "pending_missing_in_store": [],
                           "pending_resolved_since": 0}
    if hasattr(store, "experiment") and hasattr(store, "put_experiment"):
        for d in state.experiments:
            if store.experiment(d.get("experiment_id", "")) is None:
                store.put_experiment(ExperimentRecord.from_dict(d))
                rep["experiments_restored"].append(d.get("experiment_id", ""))
    if hasattr(store, "pending_all") and hasattr(store, "query"):
        open_now = {q.query_id for q in store.pending_all()}
        for d in state.pending_outcomes:
            qid = d.get("query_id", "")
            if qid in open_now:
                continue
            if store.query(qid) is None:
                rep["pending_missing_in_store"].append(qid)
            else:
                rep["pending_resolved_since"] += 1
    return rep


def restore_state(state: CheckpointState, model: Optional[nn.Module] = None,
                  optimizers: Optional[Dict[str, torch.optim.Optimizer]] = None, *, strict: bool = False, store: Any = None,
                  generators: Optional[Dict[str, torch.Generator]] = None, rng: bool = True,
                  expected_auth_hash: Optional[str] = None) -> Dict[str, Any]:
    """Apply a loaded state to live objects and return a report of everything that did not match exactly."""
    rep: Dict[str, Any] = {}
    if model is not None:
        if hasattr(model, "arch_signature"):
            rep["arch_signature_differences"] = signature_differences(state.arch_signature, dict(model.arch_signature()))
        rep["weights"] = load_weights(model, state.weights, strict=strict)
        rep["optimizers"] = {}
        for name, opt in (optimizers or {}).items():
            if name in state.optimizers:
                rep["optimizers"][name] = load_optimizer_state(opt, model, state.optimizers[name])
            else:
                rep["optimizers"][name] = {"restored": [], "fresh": ["<all>"], "dropped": [], "mismatched": [],
                                           "hyper": ["no saved state for this optimizer"]}
    if store is not None and state.replay_state:
        rep["replay"] = store.load_state_dict(state.replay_state)
    if store is not None and (state.experiments or state.pending_outcomes):
        rep["store_records"] = _restore_store_records(state, store)
    if rng:
        restore_rng(state.rng, generators)
    if expected_auth_hash is not None:
        rep["auth_config_changed"] = expected_auth_hash != state.auth_config_hash
    return rep


# ------------------------------------------------------------------------------------------------ weights-only
def export_weights_only(state: CheckpointState, out_dir: str, *, config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Write a transfer artefact: ``weights.safetensors`` (keys ``<group>::<name>``) and ``config.json`` with the
    architecture signature and fixed configuration. Nothing else from the checkpoint is exported."""
    parent = os.path.dirname(os.path.abspath(out_dir))
    os.makedirs(parent, exist_ok=True)
    tmp = os.path.join(parent, f".tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}")
    os.makedirs(tmp)
    flat = {f"{g}{GROUP_SEP}{n}": t.detach().cpu().contiguous() for g, d in state.weights.items() for n, t in d.items()}
    wp = os.path.join(tmp, "weights.safetensors")
    save_file(flat, wp, metadata={"format": EXPORT_FORMAT})
    fsync_file(wp)
    cfg = {"format": EXPORT_FORMAT, "arch_signature": state.arch_signature, "model_version": state.model_version,
           "reward_version": state.reward_version, "config": config or {},
           "group_hashes": {g: tensor_hash(d) for g, d in state.weights.items() if d},
           "n_tensors": len(flat), "weights_sha256": sha256_file(wp)}
    _write_json(cfg, os.path.join(tmp, "config.json"))
    fsync_tree(tmp)
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    os.rename(tmp, out_dir)
    fsync_dir(parent)
    return cfg


def load_weights_only(path: str, *, map_location: Any = "cpu") -> Tuple[Dict[str, Dict[str, Tensor]], Dict[str, Any]]:
    """Read a weights-only export: (group -> name -> tensor, config). Verifies the recorded hash."""
    with open(os.path.join(path, "config.json")) as fh:
        cfg = json.load(fh)
    wp = os.path.join(path, "weights.safetensors")
    if cfg.get("format") != EXPORT_FORMAT or sha256_file(wp) != cfg.get("weights_sha256"):
        raise CheckpointError(f"{path} is not an intact weights-only export")
    out: Dict[str, Dict[str, Tensor]] = {}
    for k, t in load_file(wp, device=str(map_location)).items():
        g, n = k.split(GROUP_SEP, 1)
        out.setdefault(g, {})[n] = t
    return out, cfg


def export_weights(checkpoint_path: str, out_dir: str, *, config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Weights-only export of a checkpoint on disk (a checkpoint directory, or a root: its newest intact one)."""
    return export_weights_only(load_checkpoint(checkpoint_path), out_dir, config=config)


def export_keys(path: str) -> List[str]:
    """Tensor names inside a weights-only export (without loading the tensors)."""
    with safe_open(os.path.join(path, "weights.safetensors"), framework="pt") as f:
        return sorted(f.keys())


# ------------------------------------------------------------------------------------------------ manager
@dataclass
class PromotionGates:
    """A checkpoint is promoted only on independent evidence. All metrics are oriented higher = better.

    primary               validation metric that must improve by ``min_validation_gain`` over the promoted
                          checkpoint ('' = no single primary metric)
    max_validation_drop   tolerated drop of any other validation metric
    max_retention_drop    tolerated drop of any retention metric (measured forgetting)
    min_validation        absolute floors, also applied to the first promotion
    """
    primary: str = ""
    min_validation_gain: float = 0.0
    max_validation_drop: float = 0.0
    max_retention_drop: float = 0.02
    min_validation: Dict[str, float] = field(default_factory=dict)


@dataclass
class PromotionDecision:
    promoted: bool
    checkpoint_id: str
    baseline_id: str = ""
    reasons: List[str] = field(default_factory=list)
    validation: Dict[str, float] = field(default_factory=dict)
    retention: Dict[str, float] = field(default_factory=dict)
    deltas: Dict[str, float] = field(default_factory=dict)
    ignored: List[str] = field(default_factory=list)
    #: what held-out evidence existed (``promote_learner``: held-out records per provider and whether any provider
    #: produced a held-out loss); ``{}`` when the caller supplied its own validation metrics
    held_out: Dict[str, Any] = field(default_factory=dict)


#: provenance of a metric that can justify a promotion (independent of the agent's own reward)
INDEPENDENT_PROVENANCE = ("heldout_validation", "retention", "verified_outcome", "independent_evaluator",
                          "randomized_experiment", "declared_validation", "declared_retention")
#: provenance of the agent's own reward signals: never evidence for a promotion
INTERNAL_PROVENANCE = ("internal_reward", "intrinsic_reward", "reward_model", "meta_reward", "agent_reward",
                       "self_assessment")


def _internal(name: str) -> bool:
    """Name heuristic, used only for metrics whose provenance was not declared (fail-closed safety net)."""
    n = name.lower()
    return "intrinsic" in n or "internal_reward" in n or n in ("reward", "r_psi")


def metric_value(v: Any) -> float:
    """A metric is a number, a ``(value, provenance)`` pair or ``{"value": v, "provenance": p}``."""
    if isinstance(v, dict):
        return float(v["value"])
    if isinstance(v, (tuple, list)):
        return float(v[0])
    return float(v)


def metric_provenance(name: str, v: Any, declared: Optional[Dict[str, str]], default: str) -> str:
    if isinstance(v, dict) and v.get("provenance"):
        return str(v["provenance"])
    if isinstance(v, (tuple, list)) and len(v) > 1 and v[1]:
        return str(v[1])
    if declared and name in declared:
        return str(declared[name])
    return "internal_reward" if _internal(name) else default


def provider_metric_provenance(provider: Any) -> str:
    """Provenance of a provider's held-out loss: ``provider.metric_provenance`` if it declares one (a provider whose
    target is the agent's own reward declares "internal_reward"), else held-out validation on measured outcomes."""
    return str(getattr(provider, "metric_provenance", "") or "heldout_validation")


class CheckpointManager:
    """Checkpoint root with retention, promotion gated by validation and retention metrics, and rollback."""

    def __init__(self, root: str, *, keep_last: int = 3, keep_promoted: int = 5, gates: Optional[PromotionGates] = None,
                 clock: Optional[Clock] = None, keep_optim: int = 1, keep_promoted_optim: bool = False):
        self.root = os.path.abspath(root)
        #: ACCEL (research switch, off): the newest promoted checkpoint - the rollback target - keeps its optimizer state,
        #: so a rollback restores the moments that belong to the restored weights instead of starting AdamW empty
        #: (live run 8: two rollbacks left the adapters' AdamW empty, every later slow step was lr * sign(g))
        self.keep_promoted_optim = bool(keep_promoted_optim)
        self.keep_last, self.keep_promoted = max(2, int(keep_last)), max(1, int(keep_promoted))
        #: kept checkpoints that keep their optimizer state: the newest ``keep_optim`` (cam_live.storage's retention
        #: policy: optimizer state only in the newest checkpoint of a group; weights in every kept one)
        self.keep_optim = max(0, int(keep_optim))
        self.gates = gates or PromotionGates()
        self.clock = clock or WallClock()
        os.makedirs(self.root, exist_ok=True)
        self.recovery = recover(self.root)

    # ---- basic operations --------------------------------------------------------------------------------
    def save(self, state: CheckpointState, *, notes: str = "", parent: Optional[str] = None) -> CheckpointInfo:
        if parent is None:
            last = self.latest(verify=False)
            parent = last.checkpoint_id if last else ""
        info = save_checkpoint(self.root, state, parent=parent, notes=notes, clock=self.clock)
        self.prune()
        return info

    def list(self) -> List[CheckpointInfo]:
        return list_checkpoints(self.root)

    def latest(self, *, verify: bool = True) -> Optional[CheckpointInfo]:
        return latest_valid(self.root, verify=verify)

    def get(self, checkpoint_id: str) -> Optional[CheckpointInfo]:
        for i in self.list():
            if i.checkpoint_id == checkpoint_id:
                return i
        return None

    def load(self, checkpoint_id: Optional[str] = None, *, map_location: Any = "cpu", verify: bool = True
             ) -> CheckpointState:
        return load_checkpoint(self.root, checkpoint_id, map_location=map_location, verify=verify)

    # ---- promotion ---------------------------------------------------------------------------------------
    def promotion_log(self) -> List[Dict[str, Any]]:
        return _read_log(self.root)

    def promoted_ids(self) -> List[str]:
        existing = {i.checkpoint_id for i in self.list()}
        out = []
        for ev in self.promotion_log():
            if ev.get("event") == "promote" and ev.get("promoted") and ev["checkpoint_id"] in existing:
                out.append(ev["checkpoint_id"])
        return out

    def promoted(self) -> Optional[CheckpointInfo]:
        ids = self.promoted_ids()
        return self.get(ids[-1]) if ids else None

    def _baseline_metrics(self, checkpoint_id: str) -> Tuple[Dict[str, float], Dict[str, float]]:
        for ev in reversed(self.promotion_log()):
            if ev.get("event") == "promote" and ev.get("promoted") and ev.get("checkpoint_id") == checkpoint_id:
                return ev.get("validation", {}), ev.get("retention", {})
        return {}, {}

    def promote(self, checkpoint_id: str, *, validation: Dict[str, Any], retention: Dict[str, Any],
                notes: str = "", provenance: Optional[Dict[str, str]] = None,
                held_out: Optional[Dict[str, Any]] = None) -> PromotionDecision:
        """Decide whether ``checkpoint_id`` becomes the promoted checkpoint.

        ``validation``: independent validation metrics of this checkpoint; ``retention``: its performance on
        previously acquired capabilities. Both are required and must be finite. A metric is a number or carries its
        provenance (``(value, provenance)``, ``{"value", "provenance"}``, or ``provenance[name]``); only metrics whose
        provenance is in :data:`INDEPENDENT_PROVENANCE` count. The agent's own reward (:data:`INTERNAL_PROVENANCE`)
        and unknown provenances are ignored, whatever the metric is called. A plain number is the caller's
        declaration ("declared_validation" / "declared_retention"), except that an undeclared metric named like the
        internal reward is ignored as well. The decision, the numbers and each metric's provenance are logged.
        ``held_out`` (from :func:`promote_learner`) states the held-out evidence behind ``validation``; when it says
        there is none (``evidence`` False) the refusal names it explicitly (fail closed, as the slow-step guard)."""
        g = self.gates
        prov_used: Dict[str, str] = {}
        ignored: List[str] = []
        val: Dict[str, float] = {}
        ret: Dict[str, float] = {}
        for src, dst, default in ((validation, val, "declared_validation"), (retention, ret, "declared_retention")):
            for k, v in src.items():
                pv = metric_provenance(k, v, provenance, default)
                if pv not in INDEPENDENT_PROVENANCE:
                    ignored.append(k)
                    prov_used[k] = pv
                    continue
                dst[k] = metric_value(v)
                prov_used[k] = pv
        ignored = sorted(ignored)
        base = self.promoted()
        dec = PromotionDecision(False, checkpoint_id, base.checkpoint_id if base else "", validation=val, retention=ret,
                                ignored=ignored, held_out=dict(held_out or {}))
        if held_out is not None and not held_out.get("evidence", True):
            dec.reasons.append("no held-out evidence: " + str(held_out.get("why") or "no provider has a held-out loss"))
        info = self.get(checkpoint_id)
        if info is None:
            dec.reasons.append("checkpoint not found")
        elif verify_checkpoint(info.path):
            dec.reasons.append("checkpoint is damaged")
        if not val:
            dec.reasons.append("no independent validation metric supplied")
        if not ret:
            dec.reasons.append("no retention metric supplied")
        for k, v in {**val, **ret}.items():
            if not math.isfinite(v):
                dec.reasons.append(f"metric {k} is not finite")
        if g.primary and val and g.primary not in val:
            dec.reasons.append(f"primary validation metric {g.primary} not measured")
        for k, floor in g.min_validation.items():
            if k not in val:
                dec.reasons.append(f"validation metric {k} not measured")
            elif val[k] < floor:
                dec.reasons.append(f"validation {k} {val[k]:.6g} below the floor {floor:.6g}")
        if base is not None and not dec.reasons:
            bval, bret = self._baseline_metrics(base.checkpoint_id)
            for k, old in bret.items():
                if k not in ret:
                    dec.reasons.append(f"retention metric {k} not measured")
                    continue
                dec.deltas["retention." + k] = ret[k] - old
                if ret[k] < old - g.max_retention_drop:
                    dec.reasons.append(f"retention {k} dropped {old - ret[k]:.6g} (> {g.max_retention_drop:.6g}): forgetting")
            for k, old in bval.items():
                if k not in val:
                    dec.reasons.append(f"validation metric {k} not measured")
                    continue
                dec.deltas["validation." + k] = val[k] - old
                if k == g.primary:
                    if val[k] < old + g.min_validation_gain:
                        dec.reasons.append(f"primary validation {k} gained {val[k] - old:.6g} (< {g.min_validation_gain:.6g})")
                elif val[k] < old - g.max_validation_drop:
                    dec.reasons.append(f"validation {k} dropped {old - val[k]:.6g} (> {g.max_validation_drop:.6g})")
        dec.promoted = not dec.reasons
        _append_log(self.root, {"event": "promote", "ts": self.clock.now(), "checkpoint_id": checkpoint_id,
                                "promoted": dec.promoted, "baseline_id": dec.baseline_id, "validation": val,
                                "retention": ret, "deltas": dec.deltas, "reasons": dec.reasons, "ignored": ignored,
                                "provenance": prov_used, "held_out": dec.held_out, "notes": notes})
        if dec.promoted:
            atomic_write_bytes(os.path.join(self.root, "PROMOTED"), checkpoint_id.encode())
            self.prune()
        return dec

    def rollback(self, reason: str = "") -> Tuple[CheckpointInfo, CheckpointState]:
        """Return to the last promoted checkpoint: its content becomes a new latest checkpoint (so a restart
        resumes from it) while the rejected checkpoints stay on disk for comparison until pruned."""
        base = self.promoted()
        if base is None:
            raise CheckpointError("no promoted checkpoint to roll back to")
        bad = verify_checkpoint(base.path)
        if bad:
            raise CheckpointError(f"promoted checkpoint {base.checkpoint_id} is damaged: {bad[:3]}")
        latest = self.latest(verify=False)
        state = load_checkpoint(base.path)
        state.extra = {k: v for k, v in state.extra.items() if k != "checkpoint_id"}
        info = save_checkpoint(self.root, state, parent=base.checkpoint_id, notes=f"rollback: {reason}", clock=self.clock,
                               rollback_of=latest.checkpoint_id if latest else "")
        _append_log(self.root, {"event": "rollback", "ts": self.clock.now(), "to": base.checkpoint_id,
                                "from": latest.checkpoint_id if latest else "", "new_checkpoint": info.checkpoint_id,
                                "reason": reason})
        self.prune()
        return info, state

    # ---- retention of checkpoints on disk ------------------------------------------------------------------
    def prune(self) -> List[str]:
        """Delete old checkpoints, keeping the newest ``keep_last``, the newest ``keep_promoted`` promoted ones and
        the rollback targets. Returns the removed ids."""
        infos = self.list()
        keep = {i.checkpoint_id for i in infos[-self.keep_last:]}
        keep |= set(self.promoted_ids()[-self.keep_promoted:])
        removed = []
        for i in infos:
            if i.checkpoint_id not in keep:
                trash = os.path.join(self.root, f".trash-{i.checkpoint_id}")
                os.rename(i.path, trash)
                shutil.rmtree(trash, ignore_errors=True)
                removed.append(i.checkpoint_id)
        if removed:
            fsync_dir(self.root)
        kept = [i for i in infos if i.checkpoint_id in keep]
        target = set(self.promoted_ids()[-1:]) if self.keep_promoted_optim else set()
        for i in kept[:max(0, len(kept) - self.keep_optim)]:
            if i.checkpoint_id not in target:
                strip_optimizer_state(i.path)
        return removed


# ------------------------------------------------------------------------------------------------ complete learner state
#: TaskSpec fields that make up the authorization configuration as the learner receives it (``runtime.tasks.
#: learner_view``): what it may use, where, how much, under which data permissions and stop conditions, in which mode
AUTH_FIELDS = ("resources", "interfaces", "limits", "data_permissions", "stop_conditions", "mode", "origin")


def auth_config_hash(task: Any) -> str:
    """``"sha256:<hex>"`` of the authorization-relevant fields of a task (a ``TaskSpec`` or its dict; ``""`` for
    None), for ``capture_learner(auth_config_hash=...)`` and ``restore_learner(expected_auth_hash=...)`` (CL-10). The
    authorization service's own records (operator authorization, credentials) are never visible to the learner and
    are not part of it."""
    if task is None:
        return ""
    d = task.to_dict() if hasattr(task, "to_dict") else dict(task)
    part = {k: d.get(k) for k in AUTH_FIELDS}
    return "sha256:" + hashlib.sha256(json.dumps(part, sort_keys=True, default=str).encode()).hexdigest()


def capture_learner(learner: Any, *, extra_optimizers: Optional[Dict[str, torch.optim.Optimizer]] = None,
                    generators: Optional[Dict[str, torch.Generator]] = None, lifetime_context: Any = None,
                    current_task: Optional[Dict[str, Any]] = None, auth_config_hash: str = "", reward_version: str = "",
                    extra: Optional[Dict[str, Any]] = None) -> CheckpointState:
    """Everything a restart of the learning process needs, from a ``credit.learner.ContinualLearner`` on the real
    model: all trainable groups (experiential, heads, semantic adapters, reward), the learner's optimizers (plus
    ``extra_optimizers``, e.g. the reward workstream's meta optimizer), the fast belief state, the lifetime context,
    replay sampler indices and pending-outcome pointer, learning schedules and counters, RNG states, versions, the
    architecture signature, the configuration, the credit selector and the tensor state of loss providers."""
    opts = dict(learner.optimizers)
    for k, o in (extra_optimizers or {}).items():
        if k in opts:
            raise ValueError(f"optimizer name {k!r} is already used by the learner")
        opts[k] = o
    credit = getattr(learner, "credit", None)
    if credit is not None and getattr(credit, "evaluates_experiments", False):
        try:                                   # the caller's experiment registry is in the store, hence checkpointed
            credit.record_experiments()
        except Exception as e:  # noqa: BLE001 — a checkpoint is never lost over the copy; the store keeps the last one
            warnings.warn(f"experiment records not copied before the checkpoint: {type(e).__name__}: {e}")
    fast = learner.fast_state.state_dict() if getattr(learner, "fast_state", None) is not None else None
    aux = {"providers": {p.name: p.state_dict() for p in learner.providers if hasattr(p, "state_dict")}}
    ex = dict(extra or {})
    ex["config"] = learner.cfg.to_dict()
    if getattr(learner, "credit", None) is not None:
        ex["credit"] = learner.credit.state_dict()
    return capture_state(learner.model, opts, store=learner.store, generators=generators, fast_state=fast,
                         lifetime_context=lifetime_context, current_task=current_task, schedules=learner.state_dict(),
                         auth_config_hash=auth_config_hash, model_version=learner.model_version,
                         reward_version=reward_version, extra=json.loads(json.dumps(ex, default=str)), aux_state=aux)


def restore_learner(learner: Any, state: CheckpointState, *, strict: bool = False,
                    extra_optimizers: Optional[Dict[str, torch.optim.Optimizer]] = None,
                    generators: Optional[Dict[str, torch.Generator]] = None, rng: bool = True,
                    expected_auth_hash: Optional[str] = None) -> Dict[str, Any]:
    """Apply a loaded checkpoint to a freshly built learner (same configuration, same providers registered).
    Returns the report of everything that did not match exactly. RNG states are restored last."""
    learner._sync_optimizers()
    opts = dict(learner.optimizers)
    opts.update(extra_optimizers or {})
    rep = restore_state(state, learner.model, opts, strict=strict, store=learner.store, generators=generators,
                        rng=False, expected_auth_hash=expected_auth_hash)
    if hasattr(learner.model, "mark_adapters_updated"):
        learner.model.mark_adapters_updated()
    rep["learner"] = learner.load_state_dict(state.schedules or {})
    if getattr(learner, "fast_state", None) is not None and state.fast_state is not None:
        learner.fast_state.load_state_dict(state.fast_state)
        rep["fast_state"] = "restored"
    saved = (state.aux_state or {}).get("providers", {}) if isinstance(state.aux_state, dict) else {}
    rep["provider_state"] = {"restored": [], "missing": []}
    for p in learner.providers:
        if hasattr(p, "load_state_dict"):
            if p.name in saved:
                p.load_state_dict(saved[p.name])
                rep["provider_state"]["restored"].append(p.name)
            else:
                rep["provider_state"]["missing"].append(p.name)
    if getattr(learner, "credit", None) is not None and "credit" in (state.extra or {}):
        learner.credit.load_state_dict(state.extra["credit"])
    if rng:
        restore_rng(state.rng, generators)
    return rep


def save_learner(target: Union[str, "CheckpointManager"], learner: Any, *, notes: str = "", **capture_kw: Any
                 ) -> CheckpointInfo:
    """Atomic checkpoint of the complete learner state into a checkpoint root (path or manager)."""
    state = capture_learner(learner, **capture_kw)
    if isinstance(target, CheckpointManager):
        return target.save(state, notes=notes)
    return save_checkpoint(target, state, notes=notes, clock=getattr(learner, "clock", None))


def load_learner(source: Union[str, "CheckpointManager"], learner: Any, *, checkpoint_id: Optional[str] = None,
                 strict: bool = False, map_location: Any = "cpu", **restore_kw: Any) -> Dict[str, Any]:
    """Resume: load a checkpoint (default: the newest intact one under the root) into ``learner``."""
    root = source.root if isinstance(source, CheckpointManager) else source
    state = load_checkpoint(root, checkpoint_id, map_location=map_location)
    rep = restore_learner(learner, state, strict=strict, **restore_kw)
    rep["checkpoint_id"] = state.extra.get("checkpoint_id", "")
    return rep


def promote_learner(manager: "CheckpointManager", learner: Any, *, retention: Dict[str, float],
                    validation: Optional[Dict[str, float]] = None, notes: str = "", rollback: bool = True,
                    keep_unchanged_moments: bool = False, **capture_kw: Any) -> Tuple[PromotionDecision, CheckpointInfo, Optional[Dict[str, Any]]]:
    """Checkpoint the learner and ask for promotion on independent evidence: ``validation`` (default: the negated
    held-out losses of ``learner.validate()``) and ``retention`` (``retention.retention_metrics`` of a measured
    forgetting report). When promotion is refused and ``rollback`` is set, the learner is returned to the last
    promoted checkpoint (weights, optimizers, schedules, fast state); experience is never rolled back.
    Returns (decision, the checkpoint that was judged, rollback report or None)."""
    provenance: Dict[str, str] = {}
    held_out: Optional[Dict[str, Any]] = None
    if validation is None:
        validation = {}
        names = {p.name: p for p in getattr(learner, "providers", [])}
        losses = learner.validate()
        for k, v in losses.items():
            validation[f"heldout/neg_{k}"] = -float(v)
            provenance[f"heldout/neg_{k}"] = provider_metric_provenance(names.get(k))
        store = getattr(learner, "store", None)
        counts: Dict[str, int] = {}
        if store is not None and hasattr(store, "count"):
            for name in names:
                try:
                    counts[name] = int(store.count(loss="val:" + name))
                except Exception:  # noqa: BLE001 — a store without eligibility counts: reported as unknown
                    counts[name] = -1
        n_rec = int(store.count()) if store is not None and hasattr(store, "count") else -1
        held_out = {"evidence": bool(losses), "validation_records": counts, "providers_with_loss": sorted(losses),
                    "records": n_rec}
        if not losses:
            held_out["why"] = (f"no provider has a held-out loss ({sum(c for c in counts.values() if c > 0)} held-out "
                               f"provider-records among {n_rec} records)")
    info = save_learner(manager, learner, notes=notes, **capture_kw)
    dec = manager.promote(info.checkpoint_id, validation=validation, retention=retention, notes=notes,
                          provenance=provenance, held_out=held_out)
    rb = None
    if dec.promoted and hasattr(learner, "set_slow_reference"):
        learner.set_slow_reference(info.checkpoint_id)       # the slow-update drift bound starts again here
    if not dec.promoted and rollback and manager.promoted() is not None:
        _info, state = manager.rollback("; ".join(dec.reasons)[:500])
        pre_steps = dict(getattr(learner, "sched_step", {}) or {})
        pre_hash = learner.group_hashes() if keep_unchanged_moments and hasattr(learner, "group_hashes") else {}
        rb = restore_learner(learner, state)
        rb["rolled_back_to"] = dec.baseline_id
        # a promoted checkpoint that is not the newest keeps no optimizer state (retention policy): the moments of
        # the refused trajectory do not belong to the restored weights, so the learner's optimizers start fresh
        reset, kept = [], []
        post_hash = learner.group_hashes() if keep_unchanged_moments and hasattr(learner, "group_hashes") else {}
        post_steps = dict(getattr(learner, "sched_step", {}) or {})
        for name, opt in getattr(learner, "optimizers", {}).items():
            if name not in state.optimizers:
                # ACCEL (research switch, off): a group whose weights and step count are what the promoted checkpoint
                # holds took no step since the promotion, so its moments are the promoted ones (bitwise): they belong
                # to the restored weights and are kept
                if keep_unchanged_moments and name in pre_steps and pre_steps.get(name) == post_steps.get(name) \
                        and pre_hash.get(name) is not None and pre_hash.get(name) == post_hash.get(name):
                    kept.append(name)
                    continue
                opt.state.clear()
                reset.append(name)
        rb["optimizer_state_reset"] = reset
        rb["optimizer_state_kept"] = kept
        if hasattr(learner, "set_slow_reference"):
            learner.set_slow_reference(dec.baseline_id)
    return dec, info, rb


# ------------------------------------------------------------------------------------------------ weights-only transfer
@dataclass
class ExportedModel:
    model: nn.Module
    fast_state: Any                      # a fresh fast belief state at the exported learned prior (no evidence)
    report: LoadReport
    config: Dict[str, Any]


def export_learner_weights(learner: Any, out_dir: str) -> Dict[str, Any]:
    """Weights-only export of the live learner's model with the configuration needed to rebuild it."""
    state = CheckpointState(weights=collect_weights(learner.model), arch_signature=dict(learner.model.arch_signature()),
                            model_version=learner.model_version)
    return export_weights_only(state, out_dir, config=learner.cfg.to_dict())


def load_exported_model(export_dir: str, *, cfg: Any = None, register_heads: Optional[Callable[[nn.Module], Any]] = None,
                        strict: bool = True, device: Optional[str] = None) -> ExportedModel:
    """Build a *fresh* model from configuration plus a weights-only export: no experience store, no optimizer, no
    task, and fast beliefs reset to the exported learned prior.

    ``cfg`` defaults to the configuration stored in the export. ``register_heads(model)`` must register the same
    heads the exporting process had (head modules are code, not data); with ``strict`` any tensor that does not
    find its place raises :class:`CheckpointMismatch`."""
    from ..config import CamLiveConfig
    from ..nn.model import build_model
    weights, meta = load_weights_only(export_dir)
    if cfg is None:
        if not meta.get("config"):
            raise CheckpointError(f"{export_dir} carries no configuration; pass cfg")
        cfg = CamLiveConfig.from_dict(meta["config"])
    if device is not None:
        cfg.device = device
    model = build_model(cfg)
    if register_heads is not None:
        register_heads(model)
    rep = load_weights(model, weights, strict=strict)
    if hasattr(model, "mark_adapters_updated"):
        model.mark_adapters_updated()
    diff = signature_differences(meta.get("arch_signature", {}),
                                 json.loads(json.dumps(dict(model.arch_signature()), default=str)))
    if strict and diff:
        raise CheckpointMismatch(f"architecture signature differs in {diff}", rep)
    fast = model.new_fast_state() if hasattr(model, "new_fast_state") else None
    return ExportedModel(model, fast, rep, meta)


# ------------------------------------------------------------------------------------------------ warm start (LL)
# Warm start: a new run or a new objective begins from previously acquired intelligence (amendment 2026-11-29b
# section 3E, 2026-11-29c section 6). Two modes:
#
# ``lifetime``  the lifetime continues: all neural weights (with R_psi's lifetime context, a buffer), the learner's and
#               the meta-learner's optimizer states, the learning schedules, every learned calibration (backbone-prior /
#               execution calibration, selection calibration, reward mixer / gate / validity evidence, imagination
#               calibration, outcome scaler, credit-estimator selection, goal-free calibration and its fast state) and
#               the retention-replay state (anchors and the records they need, copied into the new store), and the
#               source's learning obligations (delayed outcomes of its decisions that are still to be measured:
#               :func:`carry_obligations`). The new run keeps its own objective-specific ledger and records:
#               experience store, outcome ledger, prediction / experiment registries, pending outcomes, meta-update
#               events, caches and RNG are fresh apart from what those obligations bring along.
# ``weights``   acquired neural weights only (arm E): no optimizer state, no written memory, no replay records, no
#               calibration, no fast / temporary adaptive state (fast beliefs at the loaded learned prior, R_psi's
#               lifetime context reset, placebo controls drawn at the loaded R_psi), no own records.
#
# The rule that decides what is objective-specific: anything keyed by ids of the source run's records, ledger entries,
# queries, predictions or experiments, or describing its objective, stays behind; statistics and parameters that
# summarise past evidence without referring to such records carry over (``lifetime`` only).
WARM_MODES = ("lifetime", "weights")
#: a run's private copy of its warm-start source: <run>/init/{checkpoint|weights}/ and the original's identity here
INIT_DIR, INIT_SOURCE = "init", "source.json"
#: state that continues in ``lifetime`` mode, by owner (keys of the owner's ``state_dict``); everything else of the
#: owner is the fresh run's own. Extend these tuples when a new lifetime-level statistic is added.
LIFETIME_KEYS: Dict[str, Tuple[str, ...]] = {
    "learner": ("counters", "sched_step", "lr", "clip", "slow_guard"),
    "meta": ("mixer", "life", "promo", "promo_scale", "u_ema", "n_events", "optimizer", "stats", "gate", "selection",
             "validity", "placebos"),
    "agent": ("lifetime", "novelty_pool", "prior_calibration", "exec_calibration", "retention_sets",
              "retention_ref", "la", "lcl", "carry_reasoning", "operator_msgs", "known_accounts"),
    "credit": ("selector",),
    "extra": ("scaler", "planner"),
    "aux": ("goal_free", "goal_free_fast"),
}
#: parts of a carried state that refer to the source run's decisions / records: emptied (owner.key -> {field: empty});
#: a ``pending`` map keeps the entries of the decisions whose outcomes are carried (``warm_state(keep=...)``)
LIFETIME_CLEAR: Dict[str, Dict[str, Any]] = {
    "meta.validity": {"rows": [], "slot": {}},          # pending rows wait for the source's decisions' outcomes
    "agent.la": {"pending": {}, "history": []},         # LA: decisions awaiting their predictions' outcomes
    "agent.lcl": {"pending": {}, "intention": None, "objectives": []},   # LCL: the source's decisions / objectives
}
#: learner providers whose state carries over in ``lifetime`` mode besides those that declare ``carries_lifetime``
LIFETIME_PROVIDERS = ("retention",)
#: what each mode carries (recorded with the provenance; the documentation of the two modes)
WARM_START_CONTENTS: Dict[str, Dict[str, List[str]]] = {
    "lifetime": {"carried": ["weights (all trainable groups + persistent buffers, incl. R_psi's lifetime context)",
                             "optimizer states (learner groups + reward_meta)", "learner schedules / counters",
                             "meta-learner calibration (mixer, gate, selection, validity evidence without pending rows, "
                             "placebos, u_ema, meta optimizer)", "agent calibration (backbone prior, execution, "
                             "pooled novelty, lifetime count)", "credit-estimator selection", "outcome scaler",
                             "imagination calibration", "goal-free calibration + fast state",
                             "retention-replay state (+ the records it references)",
                             "learning obligations: unresolved outcome queries whose horizon has not expired, with "
                             "the decisions' records, their LCL / LA pending evidence entries and LA's predictions "
                             "(same ids; asked by this run's runtime)"],
                 "fresh": ["experience store", "outcome ledger", "prediction / experiment registries",
                           "pending outcomes (apart from the carried obligations)",
                           "meta-update events and cached batches", "predictor cache / detectors",
                           "objective fast beliefs (reset to the learned prior)", "persistent core state",
                           "RNG (seeded by the configuration)", "run records"]},
    "weights": {"carried": ["weights (all trainable groups + persistent buffers; R_psi's lifetime context reset)"],
                "fresh": ["everything else: optimizer, calibration, schedules, written memory, replay records, fast "
                          "and temporary adaptive state, ledger, registries, RNG, run records"]},
}


class WarmStartError(CheckpointError):
    pass


class WarmStartMismatch(WarmStartError):
    """The source's architecture does not match the model being built (refused, never loaded partially)."""

    def __init__(self, msg: str, problems: Sequence[str]):
        super().__init__(msg)
        self.problems = list(problems)


@dataclass
class WarmSource:
    path: str                      # checkpoint directory or weights-only export directory
    kind: str                      # "checkpoint" | "export"
    checkpoint_id: str
    identity_sha256: str           # sha256 of the source's MANIFEST.json / config.json
    arch_signature: Dict[str, Any]
    source_run: str = ""           # the run directory the checkpoint belongs to ("" when unknown)
    lineage: List[Dict[str, Any]] = field(default_factory=list)   # the source's own warm starts, oldest first
    copied_from: Dict[str, Any] = field(default_factory=dict)     # a run's private copy (<run>/init): the original

    def store_path(self) -> str:
        """The source run's experience store ("" when there is none next to it)."""
        for base in ([os.path.join(os.path.dirname(self.path), "store")] +
                     ([os.path.join(self.source_run, "learner")] if self.source_run else [])):
            p = os.path.join(base, "experience.sqlite")
            if os.path.isfile(p):
                return p
        return ""


def _jsonish(x: Any) -> Any:
    return json.loads(json.dumps(x, default=str))


def resolve_warm_source(path: str, *, verify: bool = True) -> WarmSource:
    """A warm-start source: a checkpoint directory, a weights-only export, a checkpoint root (its newest intact
    checkpoint) or a run directory (the newest intact checkpoint under ``<run>/checkpoints``). Verified."""
    p = os.path.abspath(str(path).rstrip("/"))
    if not os.path.isdir(p):
        raise WarmStartError(f"warm start: {p} is not a directory")
    if not os.path.isfile(os.path.join(p, MANIFEST)) and not os.path.isfile(os.path.join(p, "config.json")):
        root = os.path.join(p, "checkpoints") if os.path.isdir(os.path.join(p, "checkpoints")) else p
        info = latest_valid(root, verify=verify)
        if info is None:
            raise WarmStartError(f"warm start: no intact checkpoint under {root}")
        p = info.path
    if os.path.isfile(os.path.join(p, MANIFEST)):
        if verify:
            bad = verify_checkpoint(p)
            if bad:
                raise WarmStartError(f"warm start: checkpoint {p} is damaged: {bad[:3]}")
        m = _read_manifest(p)
        if m is None:
            raise WarmStartError(f"warm start: {p} is not a complete checkpoint")
        up = os.path.dirname(p)
        run = os.path.dirname(up) if os.path.basename(up) == "checkpoints" else ""
        copied: Dict[str, Any] = {}
        if os.path.isfile(os.path.join(up, INIT_SOURCE)):          # <run>/init/<copy>: the original it was copied from
            with open(os.path.join(up, INIT_SOURCE)) as fh:
                copied = json.load(fh)
            run = str(copied.get("source_run", ""))
        lineage = list(m["init_from"].get("lineage", [])) + [{k: v for k, v in m["init_from"].items()
                                                              if k != "lineage"}] if m.get("init_from") else []
        return WarmSource(p, "checkpoint", m["checkpoint_id"], sha256_file(os.path.join(p, MANIFEST)),
                          _jsonish(m.get("arch_signature") or {}), run, lineage, copied)
    with open(os.path.join(p, "config.json")) as fh:
        cfg = json.load(fh)
    if cfg.get("format") != EXPORT_FORMAT:
        raise WarmStartError(f"warm start: {p} is neither a checkpoint nor a weights-only export")
    if verify and sha256_file(os.path.join(p, "weights.safetensors")) != cfg.get("weights_sha256"):
        raise WarmStartError(f"warm start: weights-only export {p} is damaged")
    copied = {}
    if os.path.isfile(os.path.join(os.path.dirname(p), INIT_SOURCE)):
        with open(os.path.join(os.path.dirname(p), INIT_SOURCE)) as fh:
            copied = json.load(fh)
    return WarmSource(p, "export", str(copied.get("checkpoint_id") or cfg.get("checkpoint_id") or os.path.basename(p)),
                      sha256_file(os.path.join(p, "config.json")), _jsonish(cfg.get("arch_signature") or {}),
                      str(copied.get("source_run", "")), list(copied.get("lineage", [])), copied)


def load_warm_state(src: WarmSource, *, map_location: Any = "cpu") -> CheckpointState:
    """The source as a :class:`CheckpointState` (an export: weights and signature only). Already verified."""
    if src.kind == "checkpoint":
        return load_checkpoint(src.path, map_location=map_location, verify=False)
    weights, cfg = load_weights_only(src.path, map_location=map_location)
    return CheckpointState(weights=weights, arch_signature=dict(cfg.get("arch_signature") or {}),
                           model_version=str(cfg.get("model_version", "")))


def _flat(d: Any, prefix: str = "") -> Dict[str, Any]:
    if isinstance(d, dict):
        out: Dict[str, Any] = {}
        for k, v in d.items():
            out.update(_flat(v, f"{prefix}{k}."))
        return out if out or not prefix else {prefix[:-1]: {}}
    return {prefix[:-1]: d}


#: signature entries whose *changed* value is a real incompatibility (the acquired weights would mean something else):
#: the backbone's identity and layout, the semantic width, the experiential core. A value present only in the current
#: signature is an addition (a new option) and is noted, not refused. Any tensor whose shape changed is refused too.
WARM_GUARDED = ("backbone.name", "backbone.revision", "backbone.hidden", "backbone.n_layers", "backbone.vocab",
                "backbone.d_sem", "backbone.pretrained", "backbone.tap_layer_ids", "backbone.bridge.layer_ids",
                "backbone_config.name", "backbone_config.revision", "d_sem", "core.")


def _guarded(path: str) -> bool:
    return any(path == g or (g.endswith(".") and path.startswith(g)) for g in WARM_GUARDED)


def warm_signature_check(saved: Dict[str, Any], current: Dict[str, Any], *, allow: Sequence[str] = ()
                         ) -> Tuple[List[str], List[str], Dict[str, List[str]]]:
    """Compare the source's architecture signature with the model's. Returns (problems, notes, heads) where
    ``heads`` = {"new": heads only in the model, "dropped": heads only in the source}.

    The lifetime survives architecture additions: added heads, modules and options are noted (their tensors start
    from their initial values), removed heads are noted (their tensors are dropped), other changed settings are
    noted. A problem (refused) is only a real incompatibility: a changed value of a :data:`WARM_GUARDED` entry (another
    backbone or backbone layout, another d_sem, another core) or an existing head that is now another module type;
    tensor shapes are checked separately (:func:`warm_load_weights`). ``allow``: dotted paths whose difference is
    accepted anyway (noted)."""
    s, c = _jsonish(saved or {}), _jsonish(current or {})
    sh, ch = dict(s.pop("heads", {}) or {}), dict(c.pop("heads", {}) or {})
    heads = {"new": sorted(set(ch) - set(sh)), "dropped": sorted(set(sh) - set(ch))}
    notes = [f"new head {h}: starts from its initial values" for h in heads["new"]] + \
            [f"head {h} of the source is not in this model: its tensors are dropped" for h in heads["dropped"]]
    problems = []
    for h in sorted(set(sh) & set(ch)):
        if (sh[h] or {}).get("type") != (ch[h] or {}).get("type"):
            problems.append(f"heads.{h}.type: {sh[h].get('type')!r} -> {ch[h].get('type')!r}")
        elif sh[h] != ch[h]:
            notes.append(f"head {h} changed {sh[h]} -> {ch[h]}: matching tensors load, added ones start fresh")
    fs, fc = _flat(s), _flat(c)
    for k in sorted(set(fs) | set(fc)):
        a, b = fs.get(k, "<absent>"), fc.get(k, "<absent>")
        if a == b:
            continue
        d = f"{k}: {a!r} -> {b!r}"
        if _guarded(k) and a != "<absent>":
            problems.append(d)
        else:
            notes.append(("added setting " if a == "<absent>" else "changed setting ") + d)
    if allow:
        kept = []
        for p in problems:
            if any(p.startswith(x) for x in allow):
                notes.append("allowed difference " + p)
            else:
                kept.append(p)
        problems = kept
    return problems, notes, heads


def warm_mismatch_message(src: WarmSource, problems: Sequence[str]) -> str:
    sb = (src.arch_signature.get("backbone") or {}) if isinstance(src.arch_signature, dict) else {}
    lines = [f"warm start REFUSED: the architecture of {src.path} ({src.kind} {src.checkpoint_id}) differs from the "
             f"model this configuration builds in {len(problems)} place(s):"] + [f"  - {p}" for p in problems[:20]]
    if len(problems) > 20:
        lines.append(f"  ... and {len(problems) - 20} more")
    if any(p.startswith(("backbone.", "d_sem", "backbone_config.")) for p in problems):
        lines.append(f"The acquired weights belong to backbone {sb.get('name', '?')} (d_sem {src.arch_signature.get('d_sem')}); "
                     "backbone-specific weights (semantic adapters, latent bridge, the core's semantic input) do not "
                     "transfer unchanged to another backbone. That needs a migration, not a warm start.")
    lines.append("Nothing was loaded. Added heads, modules and settings are accepted (they start fresh); refused are "
                 "only another backbone / layout / d_sem / core or a changed tensor shape. Use the configuration the "
                 "source was trained with, or name a difference known to be harmless with --init-allow (dotted path).")
    return "\n".join(lines)


def _under(name: str, heads: Sequence[str]) -> bool:
    return any(name.startswith(f"heads.{h}.") for h in heads)


def warm_load_weights(model: nn.Module, weights: Dict[str, Dict[str, Tensor]],
                      heads: Optional[Dict[str, List[str]]] = None) -> LoadReport:
    """Load the source's tensors into ``model`` by name. Checked completely before anything is copied: a tensor whose
    shape differs between the source and the model refuses the warm start (named). Model tensors the source lacks
    (added modules) keep their fresh initial values (``LoadReport.missing``); source tensors the model lacks (removed
    modules) are dropped (``LoadReport.unexpected``); both are recorded by the caller."""
    flat = {n: t for d in weights.values() for n, t in d.items()}
    target = {n: p for n, p in model.named_parameters() if p.requires_grad}
    persistent = set(model.state_dict().keys())
    target.update({n: b for n, b in model.named_buffers() if n in persistent and BUFFER_GROUP in weights})
    bad = [f"{n}: shape {tuple(t.shape)} in the source, {tuple(target[n].shape)} in the model"
           for n, t in flat.items() if n in target and tuple(target[n].shape) != tuple(t.shape)]
    if bad:
        raise WarmStartMismatch("warm start REFUSED: existing tensors changed shape (nothing was loaded):\n  - " +
                                "\n  - ".join(bad[:12]) + (f"\n  ... and {len(bad) - 12} more" if len(bad) > 12 else ""),
                                bad)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                    # added / removed modules are recorded by the caller
        return load_weights(model, weights, strict=False)


def module_prefixes(names: Sequence[str], depth: int = 3) -> Dict[str, int]:
    """Tensor names grouped by their first ``depth`` dotted components (a compact record of added / dropped modules)."""
    out: Dict[str, int] = collections.Counter(".".join(n.split(".")[:depth]) for n in names)
    return dict(sorted(out.items()))


def overlay(fresh: Dict[str, Any], saved: Optional[Dict[str, Any]], keys: Sequence[str]) -> Dict[str, Any]:
    """``fresh`` with the entries ``keys`` taken from ``saved`` where it has them (lifetime parts over a fresh state)."""
    out = dict(fresh)
    for k in keys:
        if isinstance(saved, dict) and k in saved:
            out[k] = saved[k]
    return out


def warm_state(owner: str, fresh: Dict[str, Any], saved: Optional[Dict[str, Any]],
               keep: Iterable[str] = ()) -> Dict[str, Any]:
    """``owner``'s state in a continued lifetime: ``fresh`` (the new run's own) with the source's
    ``LIFETIME_KEYS[owner]`` entries, the parts of them that refer to the source's decisions emptied
    (``LIFETIME_CLEAR``) - except the ``pending`` entries of the decisions ``keep`` (decision ids whose outcomes
    this run measures: :func:`carry_obligations`). LA's dropped pending decisions are closed without a test
    increment: its tests apply closed decisions in decision order and would otherwise wait for them forever."""
    out = overlay(fresh, saved, LIFETIME_KEYS[owner])
    keep = set(keep)
    for path, empty in LIFETIME_CLEAR.items():
        o, _, key = path.partition(".")
        if o == owner and isinstance(out.get(key), dict) and out[key] is not fresh.get(key):
            old = out[key]
            out[key] = {**old, **{k: type(v)() for k, v in empty.items()}}
            pend = old.get("pending")
            if "pending" in empty and isinstance(pend, dict):
                out[key]["pending"] = {d: v for d, v in pend.items() if d in keep}
                if path == "agent.la":
                    closed = dict(old.get("closed") or {})
                    closed.update({str(int(v["seq"])): [d, None] for d, v in pend.items()
                                   if d not in keep and isinstance(v, dict) and "seq" in v})
                    out[key]["closed"] = closed
    return out


def warm_meta_state(fresh: Dict[str, Any], saved: Dict[str, Any]) -> Dict[str, Any]:
    """The meta-learner state of a continued lifetime: the fresh run's own ledger head, objectives, events and
    records, with the source's calibration and evidence; the validity evidence keeps its tests but none of the
    source's pending rows (they wait for outcomes of the source's decisions, which never reach this run)."""
    return warm_state("meta", fresh, saved)


def provider_carries_lifetime(p: Any) -> bool:
    return bool(getattr(p, "carries_lifetime", False)) or getattr(p, "name", "") in LIFETIME_PROVIDERS


def provider_record_ids(p: Any) -> List[str]:
    """Experience records a lifetime provider's state refers to (copied into the new run's store)."""
    fn = getattr(p, "lifetime_record_ids", None)
    if callable(fn):
        return [str(x) for x in fn()]
    refs = getattr(getattr(p, "anchors", None), "refs", None)
    return [str(x) for x in refs] if isinstance(refs, dict) else []


def _store_head(store: Any) -> Optional[int]:
    """The highest lifetime sequence number in an experience store (None when it cannot be read)."""
    try:
        with store._tx() as db:
            return int(db.execute("SELECT COALESCE(MAX(seq), 0) FROM experiences").fetchone()[0])
    except Exception:  # noqa: BLE001 — another store implementation: no renumbering
        return None


#: an unresolved query of the source run is carried while its horizon has not expired: it is due, or overdue by at
#: most this many of its own horizons (a reading much later than asked for would answer another question)
CARRY_MAX_OVERDUE = 1.0
_FINAL_STATUS = ("observed", "censored", "unobservable")      # contracts.OutcomeStatus final answers


def obligation_queries(rec: Any, now: Optional[float] = None,
                       max_overdue: float = CARRY_MAX_OVERDUE) -> List[Tuple[Any, str]]:
    """The learning obligations of one experience record: its unresolved queries that the runtime asks - those the
    environment issued with the executed result (origin ``environment``) and the learner's own questions kept
    pending on the record (origin ``learner``; the agent-internal self queries are answered inside the agent) -
    as (query, origin). With ``now``: only those whose horizon has not expired (:data:`CARRY_MAX_OVERDUE`)."""
    if getattr(rec, "decision", None) is None or getattr(rec, "result", None) is None:
        return []
    final = {o.query_id for o in rec.outcomes or [] if str(o.status) in _FINAL_STATUS}
    env = {q.query_id for q in rec.result.expected_outcomes or []}
    own = {q.query_id for q in rec.queries or []}
    out: List[Tuple[Any, str]] = []
    for q in list(rec.result.expected_outcomes or []) + list(rec.pending_queries or []):
        if q.query_id in final or q.query_id in own or any(q.query_id == x.query_id for x, _ in out):
            continue
        if now is not None and float(now) > q.due_at + max_overdue * max(0.0, float(q.horizon_s)):
            continue
        out.append((q, "environment" if q.query_id in env else "learner"))
    return out


def copy_records(src_store_path: str, dst_store: Any, exp_ids: Sequence[str], *, obligations: bool = False,
                 now: Optional[float] = None) -> Dict[str, Any]:
    """Copy experience records (with the items they refer to) from the store file ``src_store_path`` into
    ``dst_store``. The source is read from a private copy of the database file (the source run stays untouched);
    records the destination already has are skipped. ``obligations``: also every record with a learning obligation
    (:func:`obligation_queries` at ``now``), listed in ``rep["obligations"]``."""
    from .replay import SqliteExperienceStore
    rep: Dict[str, Any] = {"requested": len(set(exp_ids)), "copied": [], "missing": [], "present": []}
    ids = sorted(set(exp_ids))
    if obligations:
        rep["obligations"] = []
    if not ids and not obligations:
        return rep
    work = os.path.join(os.path.dirname(os.path.abspath(dst_store.path if hasattr(dst_store, "path") else ".")),
                        f".warm-src-{uuid.uuid4().hex[:8]}")
    os.makedirs(work)
    try:
        db = os.path.join(work, "experience.sqlite")
        shutil.copy2(src_store_path, db)
        if os.path.isfile(src_store_path + "-wal"):      # transactions not yet checkpointed into the main file
            shutil.copy2(src_store_path + "-wal", db + "-wal")
        blobs = src_store_path + ".blobs"
        if os.path.isdir(blobs):
            os.symlink(blobs, db + ".blobs")             # read only: blobs are content-addressed files
        src = SqliteExperienceStore(db, durable=False)
        try:
            if obligations:
                rep["obligations"] = [r.exp_id for r in src.get_many(src.pending_exp_ids())
                                      if obligation_queries(r, now)]
                ids = sorted(set(ids) | set(rep["obligations"]))
                rep["requested"] = len(ids)
            # in lifetime order; a record whose source position is not after the destination's head (a second copy
            # pass, e.g. the retention sets after the retention provider's records) gets the next position there:
            # the store's sequence is this run's lifetime order, the source's is kept in ``renumbered``
            for r in sorted(src.get_many(ids), key=lambda x: (int(x.seq or 0), x.exp_id)):
                if dst_store.get(r.exp_id) is not None:
                    rep["present"].append(r.exp_id)
                    continue
                refs = list(dict.fromkeys(list(r.context_item_refs) + list(r.post_item_refs)))
                dst_store.put_items(src.items(refs, missing_ok=True))
                head = _store_head(dst_store)
                if r.seq and head is not None and int(r.seq) <= head:
                    rep.setdefault("renumbered", []).append([r.exp_id, int(r.seq)])
                    r.seq = 0
                dst_store.append(r)
                rep["copied"].append(r.exp_id)
            got = set(rep["copied"]) | set(rep["present"])
            rep["missing"] = [i for i in ids if i not in got]
        finally:
            src.close()
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return rep


# ------------------------------------------------------------------------------------------------ learning obligations
# A lifetime that continues into a new run directory (an authorization or budget boundary) keeps the delayed outcomes
# of its last decisions: a message's responses are measured 6 h after it was posted, an invite's joins after 24 h.
# The runtime asks such a query when it is due and the outcome attaches to the decision that registered it
# (SqliteExperienceStore.add_outcome by query id). Carried, with the ids they had: the experience record (exp_id,
# decision / action ids, behaviour probabilities, model / reward versions: as stored), its query rows, the runtime's
# pending item (``agent.carried_outcomes``, adopted by ``LiveRuntime``), the agent's query owner (and the predictor's
# environment -> predicted query alias), LCL's pending evidence entry and LA's pending entry with the predictions it
# scores (registered in this run's registry before their outcome is known). An outcome the source absorbed is part of
# the copied record: the store refuses it again; a query that is not answered stays pending (never a failure).

def carry_obligations(agent: Any, src: WarmSource) -> Dict[str, Any]:
    """Step 1 (before the agent's carried state is loaded): copy the records with learning obligations from the
    source's store into the agent's store. Returns {"records": [(record, [(query, origin)])], "decisions": ids,
    "report"}; the obligations are those still open in this run's store (an outcome absorbed by an earlier start of
    this run is not carried again)."""
    sp = src.store_path() if src.kind == "checkpoint" else ""
    if not sp:
        return {"records": [], "decisions": set(), "report": {"records": 0, "queries": 0,
                                                              "note": "no source experience store"}}
    now = float(agent.clock.now())
    c = copy_records(sp, agent.store, [], obligations=True, now=now)
    recs = []
    for r in agent.store.get_many(c["obligations"]):
        qs = obligation_queries(r, now)
        if qs:
            recs.append((r, qs))
    return {"records": recs, "decisions": {r.decision.decision_id for r, _ in recs},
            "report": {"records": len(recs), "queries": sum(len(q) for _, q in recs), "copied": len(c["copied"]),
                       "present": len(c["present"]), "missing": c["missing"][:20], "at": now}}


def _register_carried_predictions(registry: Any, rec: Any, entry: Dict[str, Any]) -> Tuple[int, bool]:
    """The predictions an LA pending entry still waits for, registered in this run's registry from the stored decision
    (same prediction ids, unresolved). Returns (registered, every goal-relevant one is known)."""
    from ..contracts import OutcomeStatus
    d = rec.decision
    i = int(entry.get("chosen", d.chosen_index))
    preds = {p.prediction_id: p for p in (d.candidates[i].predictions if 0 <= i < len(d.candidates) else [])}
    goal, done, n, ok = set(entry.get("goal_pids") or []), set(entry.get("done") or []), 0, True
    for pid in entry.get("comps") or {}:
        if pid in done or pid in registry:
            continue
        p = preds.get(pid)
        try:
            if p is None:
                raise KeyError(pid)
            registry.register(dataclasses.replace(p, registered_at=None, resolved_at=None, resolved_value=None,
                                                  resolved_status=OutcomeStatus.PENDING, nll=None))
            n += 1
        except Exception:  # noqa: BLE001 — unknown / refused (e.g. made after this run's clock): not scoreable here
            ok = ok and pid not in goal
    return n, ok


def adopt_obligations(agent: Any, carry: Dict[str, Any], st: "CheckpointState", src: WarmSource) -> Dict[str, Any]:
    """Step 2 (after the carried state is loaded with ``warm_state(keep=carry["decisions"])``): the agent-side maps
    of the carried decisions and the runtime's pending items (``agent.carried_outcomes``). An LA entry whose goal
    predictions cannot be registered here is closed without a test increment (an unknown prediction would close with
    a realised value of 0: a failure that was never observed)."""
    aux = (st.aux_state or {}).get("agent") or {} if isinstance(st.aux_state, dict) else {}
    alias = dict((aux.get("predictor") or {}).get("alias") or {})
    lcl = getattr(agent, "lcl", None)
    la = getattr(getattr(agent, "decider", None), "la", None)
    owner_map = getattr(agent, "query_owner", None)
    rep = {**carry["report"], "lcl_pending": 0, "la_pending": 0, "la_closed_unscoreable": 0, "predictions": 0}
    items: List[Dict[str, Any]] = []
    for rec, qs in carry["records"]:
        d = rec.decision
        did = d.decision_id
        eid = d.experiment_id or d.chosen.experiment_id
        owner = {"exp_id": rec.exp_id, "action_id": d.chosen.action_id, "experiment_id": eid,
                 "arm": str((d.diagnostics or {}).get("arm", ""))}
        i = d.chosen_index
        own = [p.query.query_id for p in (d.candidates[i].predictions if 0 <= i < len(d.candidates) else [])]
        for q, origin in qs:
            items.append({"query": q.to_dict(), "action_id": rec.result.action_id if origin == "environment"
                          else d.chosen.action_id, "decision_id": did, "experiment_id": eid, "not_before": 0.0,
                          "attempts": 0, "origin": origin})
            if q.query_id in alias and hasattr(agent, "predictor"):
                agent.predictor._alias[q.query_id] = alias[q.query_id]
        if isinstance(owner_map, dict):
            for qid in [q.query_id for q, _ in qs] + own:
                owner_map[qid] = dict(owner)
        if lcl is not None and did in lcl.state.pending:
            lcl.state.pending[did].update(carried=src.checkpoint_id, exp_id=rec.exp_id)   # read by decision id
            rep["lcl_pending"] += 1
        if la is not None and did in la.pending:
            n, ok = _register_carried_predictions(agent.predictions, rec, la.pending[did])
            rep["predictions"] += n
            if ok:
                rep["la_pending"] += 1
            else:
                e = la.pending.pop(did)
                if "seq" in e:
                    la._closed[int(e["seq"])] = (did, None)
                rep["la_closed_unscoreable"] += 1
    agent.carried_outcomes = items
    return rep


def warm_provenance(src: WarmSource, mode: str, **extra: Any) -> Dict[str, Any]:
    """What a warm-started run records (run.json, ``learner/init_from.json``, every checkpoint manifest)."""
    d = {"mode": mode, "path": src.path, "kind": src.kind, "checkpoint_id": src.checkpoint_id,
         "identity_sha256": src.identity_sha256, "source_run": src.source_run, "lineage": list(src.lineage),
         "contents": WARM_START_CONTENTS[mode]}
    if src.copied_from:
        d["copied_from"] = {k: v for k, v in src.copied_from.items() if k != "lineage"}
    d.update(extra)
    return d


def _checkpoint_weights(path: str, map_location: Any = "cpu") -> Dict[str, Dict[str, Tensor]]:
    wdir = os.path.join(path, "weights")
    return {f[:-len(".safetensors")]: load_file(os.path.join(wdir, f), device=str(map_location))
            for f in sorted(os.listdir(wdir)) if f.endswith(".safetensors")}


def lifetime_record_ids_of(state: CheckpointState) -> List[str]:
    """Records a ``lifetime`` warm start needs from the source store, read from the checkpoint alone: the retention
    anchors, the agent's retention sets, and ``record_ids`` of any provider state that declares them."""
    ids: List[str] = []
    aux = state.aux_state if isinstance(state.aux_state, dict) else {}
    for name, st in (aux.get("providers") or {}).items():
        if not isinstance(st, dict):
            continue
        ids += [str(x) for x in st.get("record_ids", []) or []]
        refs = (st.get("anchors") or {}).get("refs") if isinstance(st.get("anchors"), dict) else None
        if isinstance(refs, dict):
            ids += [str(x) for x in refs]
    ag = (state.extra or {}).get("agent") or {}
    for v in (ag.get("retention_sets") or {}).values():
        ids += [str(x) for x in v]
    return sorted(set(ids))


def stage_warm_source(path: str, run_dir: str, mode: str, *, owner_uid: Optional[int] = None) -> Dict[str, Any]:
    """Make the run's private, verified copy of a warm-start source in ``<run_dir>/init`` (the original is only
    read): ``lifetime`` -> the complete checkpoint (``init/checkpoint``) and a store holding just the records its
    retention state refers to and those with learning obligations (``init/store``); ``weights`` -> a weights-only export
    (``init/weights``: tensors, signature and configuration, nothing else). ``init/source.json`` names the original.
    ``owner_uid``: the learner's uid in a separated run (the copy is chowned to it). Returns the provenance."""
    if mode not in WARM_MODES:
        raise WarmStartError(f"warm start: unknown mode {mode!r} (one of {', '.join(WARM_MODES)})")
    src = resolve_warm_source(path)
    if mode == "lifetime" and src.kind != "checkpoint":
        raise WarmStartError(f"warm start: mode 'lifetime' needs a complete checkpoint; {src.path} is a weights-only "
                             "export (use --init-mode weights)")
    init = os.path.join(os.path.abspath(run_dir), INIT_DIR)
    if os.path.exists(init):
        raise WarmStartError(f"warm start: {init} already exists (a run is warm-started once)")
    tmp = init + f".tmp-{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    prov = warm_provenance(src, mode)
    extra: Dict[str, Any] = {}
    try:
        if mode == "lifetime":
            shutil.copytree(src.path, os.path.join(tmp, "checkpoint"), copy_function=shutil.copy2)
            bad = verify_checkpoint(os.path.join(tmp, "checkpoint"))
            if bad:
                raise WarmStartError(f"warm start: the copy of {src.path} does not verify: {bad[:3]}")
            ids = lifetime_record_ids_of(load_checkpoint(os.path.join(tmp, "checkpoint"), verify=False))
            extra["retention_records"] = len(ids)
            sp = src.store_path()
            if ids and not sp:
                raise WarmStartError(f"warm start: the checkpoint's retention state refers to {len(ids)} records but "
                                     f"the source run's experience store was not found next to {src.path}")
            if sp:              # the retention records and every record with a learning obligation (carry_obligations)
                from .replay import SqliteExperienceStore
                os.makedirs(os.path.join(tmp, "store"))
                dst = SqliteExperienceStore(os.path.join(tmp, "store", "experience.sqlite"), durable=True)
                try:
                    rep = copy_records(sp, dst, ids, obligations=True)
                finally:
                    dst.close()
                want = set(ids)
                extra["retention_records_copied"] = sum(1 for i in rep["copied"] if i in want)
                extra["retention_records_missing"] = rep["missing"][:20]
                extra["obligation_records"] = len(rep["obligations"])
            staged = os.path.join(init, "checkpoint")
        else:
            if src.kind == "export":
                shutil.copytree(src.path, os.path.join(tmp, "weights"), copy_function=shutil.copy2)
                cfg = load_weights_only(os.path.join(tmp, "weights"))[1]
            else:
                with open(os.path.join(src.path, "state.json")) as fh:
                    js = json.load(fh)
                state = CheckpointState(weights=_checkpoint_weights(src.path), arch_signature=src.arch_signature,
                                        model_version=str(js.get("model_version", "")),
                                        reward_version=str(js.get("reward_version", "")))
                conf = (js.get("extra") or {}).get("config")
                cfg = export_weights_only(state, os.path.join(tmp, "weights"), config=conf if isinstance(conf, dict)
                                          else None)
            extra["group_hashes"] = cfg.get("group_hashes", {})
            staged = os.path.join(init, "weights")
        prov.update(extra)
        _write_json({k: v for k, v in prov.items() if k != "contents"}, os.path.join(tmp, INIT_SOURCE))
        fsync_tree(tmp)
        os.rename(tmp, init)
        fsync_dir(os.path.dirname(init))
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    if owner_uid is not None and os.geteuid() == 0:
        for d, dirs, files in os.walk(init):
            for n in [d] + [os.path.join(d, x) for x in dirs + files]:
                os.lchown(n, owner_uid, -1)
        os.chmod(init, 0o700)
    prov["staged"] = staged
    return prov
