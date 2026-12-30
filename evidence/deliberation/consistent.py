"""Use joint assignments in both the live investigation and the final D01 artifact."""
import numpy as np
from collections import Counter
from consistency import Relations,Exhausted
from quotient import Space,ids,cost,design
from memory import Evidence,Program,apply,execute,compile_vm,size,X
from induction import induce

class Editor:
    def __init__(self,commission,model,limit=100000):
        self.obs=Evidence(commission)
        if len(self.obs.options)!=1:
            raise ValueError('ambiguous unpartitioned update')
        if any(len(set(w))!=1 for w,_ in commission):
            raise ValueError('commission requires constant inputs')
        self.join=Relations()
        self.join.append([0],[[0]])
        self.space=Space()
        self.counts=Counter()
        self.limit=limit
        self.model=model
        self.pending=None
        self.cached=None
        self.failed=False
    def pay(self,w,y):
        if self.failed:
            raise ValueError('failed session')
        if not w or w[0]!=0 or len(w)!=len(y):
            raise ValueError('bad input')
        if self.pending is not None and self.pending!=list(w):
            raise ValueError('reply for a different question')
        self.cached=None
        self.pending=None
        self.failed=True
        self.obs.observe(list(w),list(y))
        # Keep the full joint possibilities, even when no new label is forced.
        keys,paths=self.obs.relations[-1]
        self.join.append(keys,paths.tolist())
        self.failed=False
    def propose(self):
        if self.failed:
            raise ValueError('failed session')
        if self.cached is not None:
            return self.cached
        x,y=self.obs.labels()
        self.space.update(x,y)
        options={}
        w,v=zip(*self.obs.tape)
        for group in cost:
            for mask in ids(self.space.live&group):
                feasible=False
                self.counts['mask_attempts']+=1
                for mapping in self.join.search(lambda j:j&mask,self.counts,self.limit):
                    feasible=True
                    keys=np.array(sorted(mapping))
                    vals=np.array([mapping[i] for i in keys],np.int8)
                    t=induce(keys,vals,self.model,depth=10,ledger=self.counts)
                    if t in options:
                        continue
                    try:
                        raw=compile_vm(self.obs.body,t,self.obs.sign)
                    except ValueError:
                        self.counts['too_large']+=1
                        continue
                    # Execute the actual serialized graph on all observations.
                    vm=Program.load(raw)
                    self.counts['paid_replays']+=len(w)
                    if [vm.run(list(q)) for q in w]!=[list(r) for r in v]:
                        raise AssertionError('graph fails paid transcript')
                    options[t]=(mask,raw)
                    if len(options)>=24:
                        break
                if not feasible:
                    self.space.live &= ~(1<<mask)
                    self.counts['joint_rejections']+=1
                if len(options)>=24:
                    break
            if options:
                break
        if not options:
            raise ValueError('no verified graph')
        self.cached=sorted(((t,m,raw) for t,(m,raw) in options.items()),key=lambda a:size(a[0]))
        return self.cached
    def ask(self,seed):
        if self.pending is not None:
            raise ValueError('unanswered question')
        candidates=self.propose()
        x,y=self.obs.labels()
        masks=list(dict.fromkeys(m for _,m,_ in candidates))
        words,_=design(masks,x,y,np.random.default_rng(seed))
        # Prefer an explicit divergent witness, including disagreement over a
        # previously visited context. Forecast every offer with executable graphs.
        if len(candidates)>1:
            a=np.stack([apply(t,X) for t,_,_ in candidates])
            diff=np.flatnonzero((a!=a[:1]).any(0))
            if len(diff):
                words[0,1]=diff[0]
        preds=[]
        for t,m,raw in candidates:
            vm=Program.load(raw)
            preds.append([tuple(vm.run(w)) for w in words.tolist()])
        self.counts['offer_forecasts']+=len(words)*len(candidates)
        def value(i):
            return (len({p[i] for p in preds}),
                    sum(len(set(words[i]&m)-set(x&m)) for m in masks))
        i=max(range(len(words)),key=value)
        self.pending=words[i].tolist()
        return list(self.pending),[p[i] for p in preds]
    def export(self):
        if self.pending is not None:
            raise ValueError('unanswered question')
        return self.propose()[0][2]
