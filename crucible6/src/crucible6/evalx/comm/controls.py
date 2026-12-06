"""Task-level communication controls (INTERFACE_CONTRACTS_v3 8.3): what receivers get instead of the sent stream.

    C0 intact | C1 ablated (silence; senders still choose, pay and log) | C2 shuffled (each sender slot's stream from
    another evaluation episode, seeded derangement) | C3 random (each non-silent delivered utterance replaced by an
    i.i.d. draw from the pooled channel marginal of non-silent utterances) | C4 delayed by k ticks | C5 matched-
    compute no-channel TRAINING (a separate training run; ``matched_compute_mismatches`` checks it is matched).

Streams are ``utter[E, T, A, B]`` (episodes, ticks, sender slots, symbols per tick; 0 = silence). C1-C4 act on what
is DELIVERED to receivers (the observation), never on the world state: speakers' energy, costs and logs are those of
C0. ``OnlineControl`` applies a condition tick by tick inside an evaluation rollout (C2 and C3 need the C0 streams
of the same evaluation episodes, so C0 is evaluated first). Everything is seeded and paired with C0 (same
checkpoints, worlds and seeds).
"""
from __future__ import annotations

import numpy as np

CONDITIONS = ("C0", "C1", "C2", "C3", "C4", "C5")
EVAL_CONDITIONS = ("C0", "C1", "C2", "C3", "C4")


def derangement(n: int, seed: int) -> np.ndarray:
    """A seeded permutation without fixed points (Sattolo's algorithm: a uniformly random n-cycle); n >= 2."""
    if n < 2:
        raise ValueError("a derangement needs n >= 2 episodes")
    g = np.random.default_rng(seed)
    p = np.arange(n)
    for i in range(n - 1, 0, -1):
        j = int(g.integers(0, i))
        p[i], p[j] = p[j], p[i]
    return p


def ablate(utter) -> np.ndarray:
    return np.zeros_like(np.asarray(utter))


def shuffle_streams(utter, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """C2: episode e's sender slot i receives slot i's stream from episode perm[e] (perm a derangement), at the same
    ticks. Returns (delivered, perm)."""
    U = np.asarray(utter)
    perm = derangement(U.shape[0], seed)
    return U[perm].copy(), perm


def channel_marginal(utter) -> np.ndarray:
    """Pooled marginal of non-silent utterance frames: the array of every non-silent [B] frame (all senders)."""
    U = np.asarray(utter)
    frames = U.reshape(-1, U.shape[-1])
    return frames[np.any(frames > 0, axis=1)]


def random_from_marginal(utter, seed: int, marginal=None) -> np.ndarray:
    """C3: every non-silent delivered frame is replaced by an i.i.d. draw from the pooled channel marginal; silent
    frames stay silent (when to speak is kept, what is said is random)."""
    U = np.asarray(utter).copy()
    pool = channel_marginal(U) if marginal is None else np.asarray(marginal)
    flat = U.reshape(-1, U.shape[-1])
    live = np.flatnonzero(np.any(flat > 0, axis=1))
    if live.size and len(pool):
        g = np.random.default_rng(seed)
        flat[live] = pool[g.integers(0, len(pool), live.size)]
    return flat.reshape(U.shape)


def delay(utter, k: int) -> np.ndarray:
    """C4: receivers get the stream k ticks late (the first k ticks of every episode are silent)."""
    U = np.asarray(utter)
    out = np.zeros_like(U)
    if k < U.shape[1]:
        out[:, k:] = U[:, :U.shape[1] - k]
    return out


def apply_control(cond: str, utter, seed: int = 0, k: int = 1) -> np.ndarray:
    """Delivered streams under an evaluation condition (offline, whole streams)."""
    if cond == "C0":
        return np.asarray(utter).copy()
    if cond == "C1":
        return ablate(utter)
    if cond == "C2":
        return shuffle_streams(utter, seed)[0]
    if cond == "C3":
        return random_from_marginal(utter, seed)
    if cond == "C4":
        return delay(utter, k)
    raise ValueError(f"{cond} is not an evaluation-time condition (C5 is a training configuration)")


class OnlineControl:
    """A delivery filter for evaluation rollouts: ``deliver(episode, tick, sent[A, B]) -> delivered[A, B]``.

    C2 needs ``c0_streams[E, T, A, B]`` (the senders' C0 streams of the same evaluation episodes); C3 needs a pooled
    marginal (from the C0 streams); C4 keeps its own per-episode buffer."""

    def __init__(self, cond: str, c0_streams=None, seed: int = 0, k: int = 1):
        if cond not in EVAL_CONDITIONS:
            raise ValueError(f"{cond} is not an evaluation-time condition")
        self.cond, self.seed, self.k = cond, int(seed), int(k)
        self.streams = None if c0_streams is None else np.asarray(c0_streams)
        self.perm = None
        if cond == "C2":
            if self.streams is None:
                raise ValueError("C2 needs the C0 streams of the evaluation episodes")
            self.perm = derangement(self.streams.shape[0], seed)
        self.pool = channel_marginal(self.streams) if (cond == "C3" and self.streams is not None) else None
        if cond == "C3" and (self.pool is None or not len(self.pool)):
            raise ValueError("C3 needs a non-empty pooled channel marginal (C0 streams)")
        self._g = np.random.default_rng(self.seed)
        self._buf: dict = {}

    def deliver(self, episode: int, tick: int, sent) -> np.ndarray:
        sent = np.asarray(sent)
        if self.cond == "C0":
            return sent.copy()
        if self.cond == "C1":
            return np.zeros_like(sent)
        if self.cond == "C2":
            return self.streams[self.perm[episode], tick].copy()
        if self.cond == "C3":
            out = sent.copy()
            live = np.flatnonzero(np.any(out > 0, axis=1))
            if live.size:
                out[live] = self.pool[self._g.integers(0, len(self.pool), live.size)]
            return out
        buf = self._buf.setdefault(episode, [])                      # C4
        buf.append(sent.copy())
        return buf[-1 - self.k].copy() if len(buf) > self.k else np.zeros_like(sent)


MATCHED_KEYS = ("learner", "architecture", "hyperparameters", "budget", "learner_seeds", "train_world_seeds",
                "eval_world_seeds", "signal_mode", "world_config", "population")


def matched_compute_mismatches(meta_c0: dict, meta_c5: dict) -> list[str]:
    """C5 check: the no-channel training run must equal the C0 run in everything but the channel. Returns the list
    of mismatches ([] = matched): every MATCHED_KEYS entry equal, C0 trained with the channel, C5 with receivers
    ablated from step 0 (``channel_ablated_from_step0``)."""
    out = [k for k in MATCHED_KEYS if meta_c0.get(k) != meta_c5.get(k)]
    if meta_c0.get("channel_ablated_from_step0"):
        out.append("C0 run was trained with the channel ablated")
    if not meta_c5.get("channel_ablated_from_step0"):
        out.append("C5 run is not channel-ablated from step 0")
    return out


__all__ = ["CONDITIONS", "EVAL_CONDITIONS", "derangement", "ablate", "shuffle_streams", "channel_marginal",
           "random_from_marginal", "delay", "apply_control", "OnlineControl", "MATCHED_KEYS",
           "matched_compute_mismatches"]
