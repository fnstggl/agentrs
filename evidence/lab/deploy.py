"""Freeze a binary actuator table before scoring fresh configurations.
The actuator toggles the requested output after the held-out configuration is applied.
"""
from .schema import require,uint
from .worlds.bench import Console,table


class Challenge(Console):
    def __init__(self,w,domain,cap=16):
        super().__init__(w,cap)
        self._domain=frozenset(domain)
        require(all(uint(x) and x<64 for x in self._domain))
        require(len(self._domain-set(w.rows))>cap//2)

    def cases(self):
        require(self._frozen is not None)
        return [(x,self.w.correct(x)) for x in sorted(self._domain-self.observed)]


class TargetChallenge(Challenge):
    """Submit both target-specific policies before a fresh target is issued."""
    def commit(self,artifacts):
        require(self._frozen is None and not self.view.legal and len(artifacts)==2)
        self._frozen=tuple(table(a) for a in artifacts)
        self._target=None

    def issue(self,target):
        require(self._frozen is not None and self._target is None and uint(target) and target<2)
        self._target=target

    def act(self,word):
        require(self._frozen is not None and self._target is not None and uint(word) and word<64)
        return self._frozen[self._target][word]

    def cases(self):
        require(self._frozen is not None and self._target is not None)
        return [(x,y^self.w.target^self._target) for x,y in super().cases()]


def matched(records):
    """Grade different acquisition arms on the intersection, or reject the contrast."""
    common=set.intersection(*({x for x,y in r['grading']} for r in records))
    require(common)
    truth=dict(records[0]['grading'])
    for r in records:
        answers=dict(r['grading'])
        require(all(answers[x]==truth[x] for x in common))
    return [sum(r['table'][x]==truth[x] for x in common)/len(common) for r in records]
