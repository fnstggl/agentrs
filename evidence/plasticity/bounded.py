"""Ask an affordable question across the whole local version space."""
from obligations import Repair,Limit,gates,step,reachable
from collections import deque

class Bounded(Repair):
    def choose(self,horizon,limit=4096):
        if self.pending is not None:raise ValueError('outstanding probe')
        hypotheses=self.complete()
        if len(hypotheses)==1:return None
        circuits=list(map(gates,hypotheses))
        saved=[reachable(t)[1] for t in circuits]
        start=tuple([(0,)*13]*len(circuits))
        q=deque([(start,[])])
        seen={start}
        while q:
            states,w=q.popleft()
            if len(w)==horizon:continue
            options=[]
            for x in range(9):
                nxt=[step(t,s,x) for t,s in zip(circuits,states)]
                self.cost['challenge_ticks']+=len(nxt)
                choices={s[-1] for s in nxt}
                if len(choices)>1:
                    options.append((len(choices),x))
                    continue
                key=tuple(tuple(v if j in cols else 0 for j,v in enumerate(s)) for s,cols in zip(nxt,saved))
                if key not in seen:
                    if len(seen)>=limit:raise Limit('group product incomplete')
                    seen.add(key)
                    q.append((key,w+[x]))
            if options:
                x=max(options)[1]
                word=w+[x]
                forecasts=[self.read(g,word) for g in hypotheses]
                if len(set(map(tuple,forecasts)))<2:raise AssertionError('forecast mismatch')
                self.pending=word
                return list(word),forecasts
        # A bounded absence is not a proof for longer sequences.
        return self.ask()
