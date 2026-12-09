"""REX archive (SYN-SIMPLE DESIGN §1.1 'archive M' and 'validation slice V', §1.3 step 5; §6 item 2).

Stratified reservoir of M raw rows: x (fp32), target (fp32 for regression, int64 label for classification), context
tag (int16), arrival index (int64). Stratum = (class label for classification) x (context tag); quota per stratum
floor(M / #strata); an under-quota stratum evicts a random row of the largest stratum; otherwise Vitter's algorithm R
within the stratum (with one stratum this IS algorithm R). Horvitz-Thompson weight of a row of stratum s:
n_seen(s) / n_held(s).

Validation slice V = rows with arrival index = 0 (mod val_mod). ADV-FAIR on REX O4: V rows are NEVER used in an
encoder gradient step — neither from the archive nor at arrival (the learner filters incoming rows too). The
per-row "w^A" column of the design (the row's weight inside the CURRENT statistics: 1 if streamed since the last
commit, else its HT weight at that commit) is stored only for the faithful design gate; the repaired (symmetric) gate
rebuilds both readouts from the archive with the same HT weights and never reads it.
"""
from __future__ import annotations

import numpy as np


class Archive:
    def __init__(self, M: int, in_dim: int, k: int, classification: bool, val_mod: int = 5, store_wA: bool = False):
        self.M, self.d, self.k = int(M), int(in_dim), int(k)
        self.cls = bool(classification)
        self.val_mod = int(val_mod)
        self.x = np.zeros((self.M, self.d), np.float32)
        self.y = np.zeros(self.M, np.int64) if self.cls else np.zeros((self.M, self.k), np.float32)
        self.tag = np.zeros(self.M, np.int16)
        self.arr = np.zeros(self.M, np.int64)
        self.wA = np.ones(self.M, np.float64) if store_wA else None   # design gate only: weight in current stats
        self.size = 0
        self.n_seen: dict = {}
        self.held: dict = {}

    def stratum(self, y_row, tag: int) -> int:
        lab = int(np.asarray(y_row).reshape(-1)[0]) if self.cls else 0
        return lab * 4096 + int(tag)

    def strata(self) -> np.ndarray:
        lab = self.y[:self.size].astype(np.int64) if self.cls else np.zeros(self.size, np.int64)
        return lab * 4096 + self.tag[:self.size].astype(np.int64)

    def insert(self, x: np.ndarray, y: np.ndarray, tag: int, arrival0: int, rng: np.random.Generator) -> None:
        for i in range(len(x)):
            s = self.stratum(y[i], tag)
            self.n_seen[s] = self.n_seen.get(s, 0) + 1
            if self.size < self.M:
                j = self.size
                self.size += 1
            else:
                q = self.M // max(1, len(self.n_seen))
                if self.held.get(s, 0) < q:
                    big = max(sorted(self.held), key=lambda kk: self.held[kk])
                    cand = np.flatnonzero(self.strata() == big)
                    j = int(cand[rng.integers(0, len(cand))])
                    self.held[big] -= 1
                else:
                    if rng.random() >= self.held[s] / self.n_seen[s]:
                        continue
                    cand = np.flatnonzero(self.strata() == s)
                    j = int(cand[rng.integers(0, len(cand))])
                    self.held[s] -= 1
            self.x[j] = x[i]
            self.y[j] = y[i]
            self.tag[j] = tag
            self.arr[j] = arrival0 + i
            if self.wA is not None:
                self.wA[j] = 1.0
            self.held[s] = self.held.get(s, 0) + 1

    def retag(self, j: int, new_tag: int) -> None:
        """Approximate HT bookkeeping on re-tag (documented): the row moves stratum with its seen/held counts."""
        s_old = self.stratum(self.y[j], int(self.tag[j]))
        self.held[s_old] -= 1
        self.n_seen[s_old] -= 1
        self.tag[j] = new_tag
        s_new = self.stratum(self.y[j], new_tag)
        self.held[s_new] = self.held.get(s_new, 0) + 1
        self.n_seen[s_new] = self.n_seen.get(s_new, 0) + 1

    def ht_weights(self) -> np.ndarray:
        st = self.strata()
        return np.array([self.n_seen[s] / self.held[s] for s in st], np.float64)

    def is_val(self, arrival: np.ndarray) -> np.ndarray:
        return (np.asarray(arrival) % self.val_mod) == 0

    def train_idx(self, n_tags: int = 1 << 15) -> np.ndarray:
        """Archive rows usable for encoder gradient steps (V excluded; overflow-tagged rows, tag >= n_tags, too)."""
        idx = np.arange(self.size)
        return idx[(~self.is_val(self.arr[:self.size])) & (self.tag[:self.size] < n_tags)]

    def nbytes(self) -> int:
        return int(self.x.nbytes + self.y.nbytes + self.tag.nbytes + self.arr.nbytes
                   + (0 if self.wA is None else self.wA.nbytes) + 24 * (len(self.n_seen) + 1))

    def state(self) -> dict:
        keys = sorted(self.n_seen)
        return {"M": self.M, "d": self.d, "k": self.k, "cls": self.cls, "val_mod": self.val_mod, "x": self.x.copy(),
                "y": self.y.copy(), "tag": self.tag.copy(), "arr": self.arr.copy(), "size": int(self.size),
                "strata_keys": np.array(keys, np.int64),
                "n_seen": np.array([self.n_seen[s] for s in keys], np.int64),
                "held": np.array([self.held.get(s, 0) for s in keys], np.int64),
                "wA": None if self.wA is None else self.wA.copy()}

    @staticmethod
    def from_state(sd: dict) -> "Archive":
        a = Archive(int(sd["M"]), int(sd["d"]), int(sd["k"]), bool(sd["cls"]), int(sd["val_mod"]),
                    store_wA=sd.get("wA") is not None)
        if sd.get("wA") is not None:
            a.wA = np.array(sd["wA"], np.float64)
        a.x, a.y = np.array(sd["x"], np.float32), np.array(sd["y"])
        a.tag, a.arr, a.size = np.array(sd["tag"], np.int16), np.array(sd["arr"], np.int64), int(sd["size"])
        keys = [int(v) for v in np.asarray(sd["strata_keys"]).tolist()]
        a.n_seen = {s: int(v) for s, v in zip(keys, np.asarray(sd["n_seen"]).tolist())}
        a.held = {s: int(v) for s, v in zip(keys, np.asarray(sd["held"]).tolist())}
        return a
