"""Persistent observations of continuations, without a device grammar.
A discrepancy is a proof that two histories require distinct latent states.
Complete graphs are disposable. Only the proof survives their rejection.
"""
from collections import Counter,defaultdict
from random import Random
from .stream_session import fit, predict, build, deploy
from .run import digest

class History:
    def __init__(self):
        self.obs={}
        self.tests=defaultdict(dict)
        self.bad=defaultdict(set)
        self.bill=Counter()

    def learn(self,w,y):
        w=tuple(w)
        if len(w)+1!=len(y) or any(type(x)!=int or not 0<=x<4 for x in (*w,*y)):
            raise ValueError('schema')
        # Validate a complete trace before allowing any mutation.
        if any(self.obs.get(w[:i],v)!=v for i,v in enumerate(y)):
            raise ValueError('nondeterminism')
        for i,v in enumerate(y):
            h=w[:i]
            if h in self.obs:continue
            self.obs[h]=v
            for off in range(i+1):
                u,a=h[:off],h[off:]
                rows=self.tests[a]
                for z,b in rows.items():
                    self.bill['compared']+=1
                    if v!=b:
                        self.bad[u].add(z)
                        self.bad[z].add(u)
                rows[u]=v
                self.bill['facts']+=1

    def infer(self,seed=None):
        # Fold classes of histories. A transition to an old class propagates
        # constraints recursively through all edges bound earlier.
        rng=Random(seed)
        D=self.obs
        self.bill['builds']+=1
        keys=sorted(D,key=lambda x:(len(x),x))
        ids={h:i for i,h in enumerate(keys)}
        links=[{} for _ in keys]
        for h in keys[1:]:links[ids[h[:-1]]][h[-1]]=ids[h]
        forbidden=[{ids[v] for v in self.bad.get(h,())} for h in keys]
        blocks=[{0}]
        no=[forbidden[0].copy()]
        table=[[-1]*4]
        waiting={(0,a):{q} for a,q in links[0].items()}
        while waiting:
            opts=[]
            for e,nodes in waiting.items():
                candidates=[s for s,ex in enumerate(no) if ex.isdisjoint(nodes)]
                self.bill['tests']+=len(no)
                p=(len(candidates),-sum(len(links[v]) for v in nodes),rng.random() if seed is not None else e)
                opts.append((p,e,candidates))
            _,e,targets=min(opts)
            i,a=e
            def agreement(s):
                return sum(t==s for t in (r[a] for r in table))+int(i==s)
            targets.sort(key=lambda s: (-agreement(s),rng.random() if seed is not None else s))
            # Search for a consistent closing of this edge. If greedy merges
            # induce a later contradiction fall back to a lossless trie.
            for t in targets+[len(table)]:
                self.bill['attempted']+=1
                copy=[r[:] for r in table]
                copy[i][a]=t
                B=[r.copy() for r in blocks]
                N=[r.copy() for r in no]
                if t==len(table):
                    copy.append([-1]*4)
                    B.append(set())
                    N.append(set())
                Q={k:v.copy() for k,v in waiting.items()}
                todo=[(t,v) for v in Q.pop(e)]
                while todo:
                    s,x=todo.pop()
                    if x in N[s]:break
                    if x in B[s]:continue
                    B[s].add(x)
                    N[s].update(forbidden[x])
                    for u,v in links[x].items():
                        j=copy[s][u]
                        if j<0:Q.setdefault((s,u),set()).add(v)
                        else:todo.append((j,v))
                else:
                    table,blocks,no,waiting=copy,B,N,Q
                    break
                self.bill['rejects']+=1
            else:
                self.bill['fallback']+=1
                table=[[r.get(u,-1) for u in range(4)] for r in links]
                blocks=[{i} for i in range(len(keys))]
                break
        # Missing actions share an empirical modal destination.
        for u in range(4):
            c=Counter(row[u] for row in table if row[u]>=0)
            for i,row in enumerate(table):
                if row[u]<0:
                    row[u]=c.most_common(1)[0][0] if c else i
        labels=[D[keys[min(s)]] for s in blocks]
        return table,labels

    def witnesses(self):
        # Find a distinction proved by a shared nonempty continuation.
        out={}
        for a,rows in sorted(self.tests.items(),key=lambda z:(len(z[0]),z[0])):
            if not a:continue
            for u,x in rows.items():
                for v,y in rows.items():
                    if u<v and self.obs[u]==self.obs[v] and x!=y:
                        out.setdefault((u,v),a)
        return out

def sample(pool,w):
    return [predict(m,w) for m in pool]

def offer(h,pool,seed,k=10):
    # Test a tentative merger by applying to a second history a continuation
    # observed on the first. Select on disagreement, no validation labels.
    g=pool[0][0]
    groups=defaultdict(list)
    for u in h.obs:
        i=0
        for a in u:i=g[i][a]
        groups[i].append(u)
    rng=Random(seed)
    result=set()
    for a,d in h.tests.items():
        if not a:continue
        for s,us in groups.items():
            if len(us)<2:continue
            if any(u in d for u in us):
                result.update(u+a for u in us if u not in d and len(u)+len(a)<=k)
    # Deterministic before random sampling, independent of hashes.
    cand=sorted(result)
    cand=rng.sample(cand,min(64,len(cand)))
    cand=[u+tuple(rng.choices(range(4),k=k-len(u))) for u in cand]
    cand.extend(tuple(rng.choices(range(4),k=k)) for _ in range(32))
    return list(dict.fromkeys(cand))

def propose(h,key):
    candidates=[h.infer()]+[h.infer(f'{key}/{i}') for i in range(7)]
    return sorted({digest(m):m for m in candidates}.values(),key=lambda m:len(m[0]))

def run(first,ask,seed,blind=False):
    past=History()
    d=list(first)
    for w,y in d:past.learn(w,y)
    events=[]
    for i in range(8):
        key=f'continuations/{seed}/{i}'
        pool=propose(past,key)
        options=offer(past,pool,key)
        def score(w):
            votes=Counter(tuple(y) for y in sample(pool,w))
            return len(pool)**2-sum(z*z for z in votes.values())
        values=[score(w) for w in options]
        idx=0 if blind else values.index(max(values))
        w=options[idx]
        before=dict(index=idx,word=w,pred=sample(pool,w),pool=pool,scores=values,
                    alternatives=digest(options),observed=digest(d))
        stamp=digest(before)
        y=ask(w)
        assert digest(before)==stamp
        past.learn(w,y)
        d.append((w,y))
        events.append(dict(before=before,stamp=stamp))
    models=propose(past,f'continuations/{seed}/8')
    for m in models:assert all(list(predict(m,w))==list(y) for w,y in d)
    g=models[0][0]
    tokens,graphs,edge=build(dict(graph=[[0]*4],labels=[0]),g,d)
    return dict(data=d,events=events,graph=g,edits=tokens,program=deploy(g,d),
                finalists=models,edge=edge,witnesses=[[u,v,a] for (u,v),a in past.witnesses().items()],
                bill=dict(past.bill))
