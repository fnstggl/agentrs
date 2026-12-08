"""Experience records and store of the research copy (simplified ``credit.replay.ExperienceStore``).

Records are immutable history (context at decision time, candidates, chosen action, behaviour probabilities) plus
the verified outcome once it matures. Replay strata and their default mix follow credit/replay.py:64 @c8db8c48a.
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .model import KIND_ACT, KIND_OBS, KIND_OUT, DecisionInputs

DEFAULT_STRATA = {"recent": 0.30, "informative": 0.20, "success": 0.125, "failure": 0.125, "delayed": 0.15,
                  "family": 0.10}


@dataclass
class Record:
    exp_id: str
    run_id: str
    objective_id: str          # one episode = one LCL objective / trajectory
    family: str
    t: int
    seq: int
    items: np.ndarray          # [T, d_item]
    kinds: np.ndarray          # [T]
    times: np.ndarray          # [T] float64
    cands: np.ndarray          # [N, d_act]
    chosen: int
    mu: np.ndarray             # behaviour probabilities (exact propensity)
    goal: np.ndarray
    obs_before: np.ndarray
    obs_next: Optional[np.ndarray] = None
    next_time: float = 0.0
    verified: Optional[dict] = None        # {"r_obj", "new", "progress", "success"} once matured
    matured_seq: int = -1
    is_val: bool = False
    end_of_episode_before_verify: bool = False

    @property
    def result(self):
        return self.obs_next

    def next_context(self, item_dim: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Context after the decision: + ACT(chosen) + OBS(next) (for the latent transition's b_next)."""
        a = np.zeros(item_dim, np.float32)
        n_obs = len(self.obs_before)
        a[n_obs:n_obs + self.cands.shape[1]] = self.cands[self.chosen]
        o = np.zeros(item_dim, np.float32)
        o[:n_obs] = self.obs_next
        items = np.concatenate([self.items, a[None], o[None]])
        kinds = np.concatenate([self.kinds, [KIND_ACT, KIND_OBS]])
        t0 = float(self.times[-1])
        times = np.concatenate([self.times, [t0 + 1.0, self.next_time]])
        return items, kinds, times


def is_validation_episode(objective_id: str, frac: float = 0.15, salt: str = "camrehab-val") -> bool:
    """Seeded split of whole objectives (live ``val_split = "objective"``)."""
    h = int(hashlib.sha256(f"{salt}:{objective_id}".encode()).hexdigest()[:8], 16)
    return (h % 10_000) < frac * 10_000


class ExperienceStore:
    def __init__(self, seed: int = 0, max_ctx: int = 40):
        self.records: Dict[str, Record] = {}
        self.order: List[str] = []
        self.queue: List[str] = []                 # matured since the last frequent update (retrain queue)
        self.rng = random.Random(f"store:{seed}")
        self.seq = 0
        self.max_ctx = max_ctx
        self.current_family: Optional[str] = None

    # ---------------------------------------------------------------------------------------------- writes
    def add(self, rec: Record) -> None:
        self.records[rec.exp_id] = rec
        self.order.append(rec.exp_id)

    def mature(self, exp_id: str, verified: dict) -> Optional[Record]:
        r = self.records.get(exp_id)
        if r is None or r.verified is not None:
            return None
        r.verified = dict(verified)
        self.seq += 1
        r.matured_seq = self.seq
        self.queue.append(exp_id)
        return r

    def pop_queue(self) -> List[str]:
        q, self.queue = self.queue, []
        return q

    def keep_only(self, ids: Sequence[str]) -> None:
        """Warm start: the new run's store starts fresh except the given records (live: retention records)."""
        keep = set(ids)
        self.records = {k: v for k, v in self.records.items() if k in keep}
        self.order = [k for k in self.order if k in keep]
        self.queue = []

    # ---------------------------------------------------------------------------------------------- reads
    def get_many(self, ids: Sequence[str]) -> List[Record]:
        return [self.records[i] for i in ids if i in self.records]

    def train_records(self, matured: bool = True) -> List[Record]:
        out = [self.records[i] for i in self.order]
        return [r for r in out if not r.is_val and (r.verified is not None or not matured)]

    def val_records(self) -> List[Record]:
        return [self.records[i] for i in self.order if self.records[i].is_val and self.records[i].verified is not None]

    def trajectories(self, train: bool = True) -> List[Tuple[str, List[Record]]]:
        """[(objective_id, records in order)] newest objective last (records with a result only)."""
        by: Dict[str, List[Record]] = {}
        for i in self.order:
            r = self.records[i]
            if r.is_val == train or r.obs_next is None:
                continue
            by.setdefault(r.objective_id, []).append(r)
        return list(by.items())

    def sample_ids(self, n: int, strata: Optional[Dict[str, float]] = None) -> Tuple[List[str], Dict[str, int]]:
        pool = self.train_records(matured=True)
        if not pool or n <= 0:
            return [], {}
        recent = pool[-64:]
        S = {"recent": recent,
             "informative": [r for r in pool if r.verified["new"] > 0 or abs(r.verified["progress"]) > 0.25],
             "success": [r for r in pool if r.verified["r_obj"] > 0],
             "failure": [r for r in pool if r.verified["r_obj"] <= 0],
             "delayed": [r for r in pool if r.end_of_episode_before_verify],
             "family": [r for r in pool if r.family != self.current_family]}
        w = dict(strata or DEFAULT_STRATA)
        live = {k: v for k, v in w.items() if S.get(k)}
        tot = sum(live.values())
        ids, origin = [], {}
        for _ in range(n):
            u, acc, pick = self.rng.random() * tot, 0.0, None
            for k, v in live.items():
                acc += v
                if u <= acc:
                    pick = k
                    break
            pick = pick or list(live)[-1]
            r = S[pick][self.rng.randrange(len(S[pick]))]
            if r.exp_id not in ids:
                ids.append(r.exp_id)
                origin[pick] = origin.get(pick, 0) + 1
        return ids, origin


# -------------------------------------------------------------------------------------------------- batching
def make_inputs(records: Sequence, next_ctx: bool = False, item_dim: Optional[int] = None,
                only_chosen: bool = False) -> DecisionInputs:
    """Pad a list of records (or dict views with the same fields) into DecisionInputs."""
    ctxs = []
    for r in records:
        if next_ctx:
            ctxs.append(r.next_context(item_dim))
        else:
            ctxs.append((r.items, r.kinds, r.times))
    B = len(ctxs)
    T = max(len(c[0]) for c in ctxs)
    D = ctxs[0][0].shape[1]
    items = np.zeros((B, T, D), np.float32)
    kinds = np.zeros((B, T), np.int64)
    times = np.zeros((B, T), np.float64)
    pad = np.zeros((B, T), bool)
    for i, (it, kd, tm) in enumerate(ctxs):
        n = len(it)
        items[i, :n], kinds[i, :n], times[i, :n], pad[i, :n] = it, kd, tm, True
        times[i, n:] = tm[-1]
    if only_chosen:
        cands = np.stack([r.cands[r.chosen][None] for r in records])
    else:
        N = max(len(r.cands) for r in records)
        cands = np.zeros((B, N, records[0].cands.shape[1]), np.float32)
        cm = np.zeros((B, N), bool)
        for i, r in enumerate(records):
            cands[i, :len(r.cands)] = r.cands
            cm[i, :len(r.cands)] = True
    if only_chosen:
        cm = np.ones((B, 1), bool)
    goal = np.stack([r.goal for r in records]).astype(np.float32)
    return DecisionInputs(torch.from_numpy(items), torch.from_numpy(kinds), torch.from_numpy(times),
                          torch.from_numpy(pad), torch.from_numpy(cands.astype(np.float32)), torch.from_numpy(cm),
                          torch.from_numpy(goal))
