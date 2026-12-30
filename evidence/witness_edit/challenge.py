"""Challenge a shared assumption before it has produced a single error.

Deterministic evidence only. The caller supplies the intervention domain.
No access to the source model, evaluation questions or answers in propose().
"""
from dataclasses import dataclass
from hashlib import sha256
import json
import numpy as np
from separate import Learner, Decision, HEADS
from edits import change, candidates


@dataclass(frozen=True)
class Offer:
    prefix: str
    before: Decision
    choice: Decision
    edits: int
    work: int
    alternatives: tuple


class Challenger(Learner):
    def __init__(self, parents, pool, *, attempts, purchases, rank=None):
        if any(type(x) is not int or x < 0 for x in (attempts, purchases)):
            raise ValueError('caps')
        super().__init__(parents, pool)
        self.attempts = attempts
        self.purchases = purchases
        self.rank = rank
        self.tried = set()
        self.pending = None
        self.offers = []
        self.explored = 0

    def prefix(self):
        snapshot = ([p.dump() for p in self.programs],
                    [(self.pool[i], y) for i, y in zip(self.t, self.y)])
        return sha256(json.dumps(snapshot, separators=(',', ':')).encode()).hexdigest()

    def expand(self, limit):
        # Consider edits to currently consistent explanations first.
        # No parents added in this expansion are eligible until the next call.
        errors = (HEADS[:, self.s[:, self.t]] != np.asarray(self.y)).sum(2).min(0)
        streams = []
        for j in np.argsort(errors, kind='stable').tolist():
            possible = [e for e in candidates(self.programs[j]) if (j,e) not in self.tried]
            if self.rank is not None and possible:
                score = np.asarray(self.rank(self.programs[j], possible,
                    [(self.pool[i], y) for i,y in zip(self.t, self.y)]))
                if score.shape != (len(possible),) or not np.isfinite(score).all():
                    raise ValueError('ranking')
                possible = [possible[k] for k in np.argsort(-score, kind='stable')]
            if possible:
                streams.append((j, iter(possible)))
        left = min(limit, self.attempts - len(self.bills))
        while left and streams:
            later = []
            for j, stream in streams:
                e = next(stream, None)
                if e is None:
                    continue
                self.tried.add((j,e))
                start = self.transitions
                try:
                    outcome = self._add(change(self.programs[j],e), (j,e))
                except ValueError:
                    outcome = 'invalid edit'
                self.bills.append(((j,e), outcome, self.transitions-start))
                left -= 1
                if left == 0:
                    break
                later.append((j,stream))
            streams = later

    def propose(self, grammar=None, edit_cap=0):
        if self.pending is not None:
            raise ValueError('outstanding offer')
        if type(edit_cap) is not int or edit_cap < 0:
            raise ValueError('edit cap')
        start, billed = self.transitions, len(self.bills)
        if len(self.trace) >= self.purchases:
            before = Decision(None, (), (), 'purchase cap', 0)
        else:
            before = self.plan(grammar)
        d = before
        self.explored += before.work
        if (edit_cap and billed < self.attempts and before.status in
                ('agreement on pool', 'agreement on declared domain', 'outside support')):
            self.expand(edit_cap)
            # The two searches share one transition cap per decision.
            remaining = None if grammar is None else (*grammar[:3], grammar[3]-before.work)
            d = self.plan(remaining)
            self.explored += d.work
        bill = self.transitions-start + before.work + (0 if d is before else d.work)
        alternatives = tuple((self.programs[j].dump(),h) for j,h in d.survivors)
        offer = Offer(self.prefix(), before, d, len(self.bills)-billed, bill, alternatives)
        self.offers.append(offer)
        if d.action is not None:
            if len(set(d.forecast)) != 2 or d.action in (self.pool[t] for t in self.t):
                raise RuntimeError('unjustified purchase')
            self.pending = offer
        return offer

    def receive(self, offer, bit):
        if self.pending is None or self.pending is not offer or offer.prefix != self.prefix():
            raise ValueError('uncommitted or stale reply')
        d = offer.choice
        self._observe(d.action, bit)
        remaining = tuple(k for k,y in zip(d.survivors,d.forecast) if y == bit)
        if remaining != tuple(map(tuple,self.survivors().tolist())):
            raise RuntimeError('branch disagrees with committed predictions')
        self.trace.append((d,int(bit),remaining))
        self.pending = None

    def move(self, read, grammar=None, edit_cap=0):
        offer = self.propose(grammar, edit_cap)
        if offer.choice.action is not None:
            self.receive(offer, read(offer.choice.action))
        return offer.choice
