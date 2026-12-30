"""Retain the inverse constraint of every compatible open subexpression.
The complete two-operation vocabulary is never truncated by a prefix.
New partials are proposed by the same agenda that supplies fallbacks."""
from completion import *
from search import Agenda

class Archive:
    def __init__(self):
        self.index=Index()
        self.live={}
        self.ever=set()
        self.threshold=0
        self.literal={}
        self.work=Counter()
        self.cpu=0
    def extend(self,tape,extra):
        start=process_time()
        box=self.index
        n=len(box.cols)
        assert len(tape)>n and tape[:n]==box.rows
        box.extend(tape[n:])
        order=sorted(range(n,len(tape)),key=lambda j:box.cols[j].y in (0,255))
        x=np.asarray([a for a,b in tape],dtype=np.int16)
        def revise(p,z,ops,slots,old):
            if all(int(z[t])==box.cols[t].y for t in slots):
                if not old or p in self.literal:self.literal[p]=True
            else:self.literal.pop(p,None)
            for op in ops:
                key=op,p
                m=self.live[key] if old else box.universe
                for j in slots:
                    self.work['checks']+=1
                    m &= box.cols[j].filter(op,int(z[j]))
                    if not m:break
                if m:self.live[key]=m
                elif old:del self.live[key]
        if n:
            pending={p:[] for p in self.literal}
            for op,p in self.live:pending.setdefault(p,[]).append(op)
            for p,ops in pending.items():
                z=box.values[indices[p]] if p in indices else run(p,x)
                revise(p,z,ops,order,True)
            self.work['surviving_partials']+=len(pending)
        else:
            for p,z in zip(T,box.values):
                revise(p,z,range(6),order,False)
        allcols=order+list(range(n))
        # A syntax that already failed a row can never regain support.
        for p in extra:
            if p in self.ever or p in indices:continue
            self.ever.add(p)
            revise(p,run(p,x),range(7),allcols,False)
        self.work['partials']=len(self.ever)+len(T)
        self.cpu+=process_time()-start
    def ranked(self,limit=128):
        # Shortest term on either side first. This hand-coded criterion is
        # order independent so the cold control is not penalized by ordering.
        t=process_time()
        options={p:cost(p) for p in self.literal}
        for (op,p),m in self.live.items():
            q=T[(m&-m).bit_length()-1]
            options[combine(op,p,q)]=1+cost(p)+cost(q)
        out=sorted(options,key=lambda p:(options[p],str(p)))[:limit]
        self.work['options']+=len(options)
        self.cpu+=process_time()-t
        return out

class Grow:
    def __init__(self,model,rule='learn',seed=0):
        self.a=Agenda(model,seed,rule)
        self.archive=Archive()
        self.log=[]
    def step(self,tape,width):
        # Proposed terms can be useful as *parts* even if they would be
        # pruned as poor predictions at their own depth.
        extra=[]
        def capture(d,items,V):
            if 3<=d<=5:extra.extend(items)
        fallback=self.a.grow(tape,width,depth=6,observe=capture)
        self.archive.extend(tape,extra)
        self.pool=self.archive.ranked()
        self.log.append(dict(extra=len(extra),matches=len(self.pool),
            survivor=len(self.archive.live),checks=self.archive.work['checks']))
        return self.pool[0] if self.pool else fallback
    def work(self):
        return dict(agenda=dict(self.a.work),atoms=dict(self.archive.index.count),inverse=dict(self.archive.work),
                    total=self.a.cpu+self.archive.cpu,log=self.log)
