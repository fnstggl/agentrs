"""Minimal PROTOCOL §3 episode types and the adapter that wraps `clr.streams` streams into episodes.

BENCH's `clr.bench.contract` is the canonical definition of Episode / Capability; the evaluator duck-types, so any
object with these attribute names works (CHANGELOG v1.1).

`episode_from_stream` reproduces `clr.core.run_stream` exactly: the training events are the batches that
`Task.train_batches(batch_size, rng, epochs)` yields with ONE `np.random.default_rng(seed)` consumed task after task
(the only randomness run_stream uses), so a learner fed these events sees bit-identical data in the same order.
"""
from __future__ import annotations

import dataclasses
from typing import Any, Optional, Sequence

import numpy as np


@dataclasses.dataclass
class Capability:
    capability_id: str
    learned_at: Optional[int]
    kind: str
    n_classes: int
    splits: dict
    private: dict = dataclasses.field(default_factory=dict)
    valid_until: Optional[int] = None


@dataclasses.dataclass
class Episode:
    train_events: list
    boundaries: list
    capabilities: list
    in_dim: Optional[int] = None
    out_dim: Optional[int] = None
    kind: Optional[str] = None
    public_fields: list = dataclasses.field(default_factory=list)
    allow_train_test_overlap: bool = False
    name: str = ""
    meta: dict = dataclasses.field(default_factory=dict)     # evaluator-only


def episode_from_stream(stream, heldout: Sequence = (), batch_size: int = 16, epochs: int = 1, seed: int = 0,
                        dev_frac: float = 0.0) -> Episode:
    """Task t -> capability "t<t>" taught by its batches; held-out tasks -> never-trained capabilities "h<j>"
    (learned_at=None, private novel_combination=True). dev_frac > 0 moves the first dev_frac of each test set into a
    "dev_anchor" split (default 0: the sealed split is the full test set, identical to run_stream's)."""
    rng = np.random.default_rng(seed)
    events: list[dict] = []
    boundaries: list[int] = []
    caps: list[Capability] = []

    def splits(t) -> dict:
        n = len(t.x_test)
        k = int(round(n * dev_frac))
        out = {"sealed": (t.x_test[k:], t.y_test[k:])}
        if k:
            out["dev_anchor"] = (t.x_test[:k], t.y_test[:k])
        return out

    for t, task in enumerate(stream.tasks):
        if t > 0:
            boundaries.append(len(events))
        for xb, yb in task.train_batches(batch_size, rng, epochs):
            events.append({"x": xb, "y": yb})
        caps.append(Capability(f"t{t}", len(events) - 1, task.kind, int(task.n_classes), splits(task),
                               private={"task_index": t, "task_meta": dict(task.meta)}))
    for j, task in enumerate(heldout):
        caps.append(Capability(f"h{j}", None, task.kind, int(task.n_classes), splits(task),
                               private={"heldout_index": j, "task_meta": dict(task.meta), "novel_combination": True}))
    return Episode(events, boundaries, caps, in_dim=stream.in_dim, out_dim=stream.out_dim, kind=stream.kind,
                   name=stream.name, meta={"stream_fingerprint": stream.fingerprint(), "stream_meta": dict(stream.meta),
                                           "batch_size": batch_size, "epochs": epochs, "order_seed": seed})


# ---------------------------------------------------------------------------------------------------------------------
# Episode factories usable from manifests ("module:qualname" + JSON kwargs)
# ---------------------------------------------------------------------------------------------------------------------
def stream_episode(seed: int, family: str, stream_kwargs: Optional[dict] = None, batch_size: int = 16,
                   epochs: int = 1, dev_frac: float = 0.0, order_seed: Optional[int] = None) -> Episode:
    """family = a function name in clr.streams; the stream seed is `seed` (the cell seed, possibly sealed);
    held-out tasks of compositional streams become never-trained capabilities. order_seed (default = seed) seeds the
    batch order exactly as run_stream's RunConfig.seed."""
    from clr import streams
    st = getattr(streams, family)(seed=seed, **(stream_kwargs or {}))
    held: list = []
    if any(t.meta.get("heldout") for t in st.tasks):
        st, held = streams.split_heldout(st)
    return episode_from_stream(st, held, batch_size, epochs, seed if order_seed is None else order_seed, dev_frac)


def public_spec(ep: Any) -> dict:
    """What a learner may know to size itself (input/output sizes, output kind)."""
    caps = list(ep.capabilities)
    kinds = {c.kind for c in caps}
    kind = getattr(ep, "kind", None) or (kinds.pop() if len(kinds) == 1 else "mixed")
    in_dim = getattr(ep, "in_dim", None) or int(np.asarray(ep.train_events[0]["x"]).reshape(
        len(ep.train_events[0]["x"]), -1).shape[1])
    out_dim = getattr(ep, "out_dim", None)
    if out_dim is None:
        if kind == "classification":
            out_dim = max(int(c.n_classes) for c in caps)
        else:
            y = np.asarray(ep.train_events[0]["y"])
            out_dim = int(y.reshape(len(y), -1).shape[1])
    return {"in_dim": int(in_dim), "out_dim": int(out_dim), "kind": kind}
