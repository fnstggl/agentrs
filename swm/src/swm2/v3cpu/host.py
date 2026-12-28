"""Owner of the problems of the evidence forks: draws them, keeps source, provenance and judging rows, hands out single raw rows. The learner sees raw inputs, the number of inputs and of classes
(the declared label space) and the labels revealed to it, nothing else.

Development uses the tables and mechanisms that V45 already used as held-out sources, with problems never drawn before. The closed final split is not touched from here."""
import hashlib

import numpy as np

from ..investigation import episodes as E

SPLITS = {"known": ("train", 1, 1.0, E.TRAIN_FAM), "tables": ("held", "all", 1.0, E.TRAIN_FAM), "mech": ("held", "all", 0.0, E.TRAIN_FAM), "newmech": ("held", "all", 0.0, E.HELD_FAM)}
_BANK = {}


class Host:
    def __init__(self, kind, B, salt, q=128, pool=128):
        split, part, mix, fams = SPLITS[kind]
        if mix and split not in _BANK:
            _BANK[split] = E.Bank(split)
        self.kind, self.salt, self.pool, self.B = kind, salt, pool, B
        self.__it = E.items(("v3 fork", kind, salt), B, pool, q, mix, _BANK.get(split) if mix else None, part, fams)
        self.k, self.d = [int(t["k"]) for t in self.__it], [int(t["X"].shape[1]) for t in self.__it]
        self.source = [f"{t['table']}" for t in self.__it]
        self.query = [hashlib.sha256(np.nan_to_num(np.column_stack([t["X"][pool:], t["y"][pool:]]).astype(float), nan=-9.87e30).tobytes()).hexdigest()[:16] for t in self.__it]
        self.repeats = [bool(t.get("repeats", False)) for t in self.__it]                     # every judging row repeats a learning row: a test of memory

    def rows(self, i, n):
        """The first n learning rows: [(row number, raw x, y)]"""
        t = self.__it[i]
        return [(j, t["X"][j].astype(float).copy(), int(t["y"][j])) for j in range(n)]

    def questions(self, i):
        """Inputs of the judging rows; their row numbers are disjoint from the learning rows"""
        t = self.__it[i]
        return [self.pool + j for j in range(len(t["y"]) - self.pool)], [x.astype(float).copy() for x in t["X"][self.pool:]]

    def judge(self, i, lp):
        """Mixture log probabilities [q, k] -> mean log loss"""
        y = self.__it[i]["y"][self.pool:]
        return float(-np.asarray(lp)[np.arange(len(y)), y].mean())

    def judge_each(self, i, lp):
        """[K, q, k] -> loss of every child, and its log probabilities of the right answers (diagnosis only, never for a learner)"""
        y = self.__it[i]["y"][self.pool:]
        own = np.take_along_axis(np.asarray(lp), y[None, :, None], 2)[..., 0]
        return -own.mean(1), own

    def private_rows(self, i):
        """Judging rows with answers, for privileged diagnosis and tests alone"""
        t = self.__it[i]
        return t["X"][self.pool:].astype(float), t["y"][self.pool:].copy()
