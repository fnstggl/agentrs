from core import *
from collections import Counter
from time import process_time

class Agenda:
    def __init__(self,model,seed=0,rule='learn'):
        self.seed=seed
        self.model=model
        self.rule=rule
        self.layers={}
        self.preferred=[]
        self.rng=np.random.default_rng(seed)
        self.work=Counter()
        self.cpu=0
    def grow(self,records,width=10,depth=6,observe=None):
        t=process_time()
        x,y=map(lambda a:np.asarray(a,dtype=np.int16),zip(*records))
        zero=np.flatnonzero((x==0).all(1))
        if not len(zero):raise ValueError('no calibration')
        y=y-y[zero[0]]
        front={0:(list(range(8)),x.T.copy())}
        seen={v.tobytes() for v in x.T}
        seen_out=set()
        winners=[]
        layers={}
        def grade(terms,V,k):
            loss=np.abs(V-y)
            full=(loss==0).sum(1)
            quality=full*256-loss.mean(1)
            order=np.argsort(-quality,kind='stable')
            n=0
            for i in order:
                sig=V[i].tobytes()
                if sig not in seen_out:
                    winners.append((int(full[i]),float(loss[i].mean()),k,terms[i]))
                    seen_out.add(sig)
                    n+=1
                    if n==12:break
        grade(*front[0],0)
        for k in range(1,depth+1):
            items=list(self.layers.get(k,()))
            vals=[]
            if items:
                vals.append(np.array([run(p,x) for p in items]))
                self.work['replayed_nodes']+=k*len(items)
            for u in range((k-1)//2+1):
                v=k-1-u
                L,A=front[u]
                R,B=front[v]
                if not L or not R:continue
                for op in OPS:
                    z=calc(op,A[:,None,:],B[None,:,:])
                    self.work['cartesian']+=len(A)*len(B)
                    if u==v and op!=4:
                        i,j=np.triu_indices(len(A),1)
                        vals.append(z[i,j])
                        items.extend((op,L[a],R[b]) for a,b in zip(i,j))
                    else:
                        vals.append(z.reshape(-1,len(x)))
                        items.extend((op,l,r) for l in L for r in R)
                        if op==4 and u!=v:
                            vals.append(calc(op,B[None,:,:],A[:,None,:]).reshape(-1,len(x)))
                            self.work['cartesian']+=len(A)*len(B)
                            items.extend((op,r,l) for l in L for r in R)
            if not items:
                front[k]=([],np.empty((0,len(x)),np.int16))
                continue
            Q=np.concatenate(vals)
            distinct=[]
            self.work['offered']+=len(Q)
            for i,a in enumerate(Q):
                key=a.tobytes()
                if key in seen:continue
                seen.add(key)
                distinct.append(i)
            self.work['alias']+=len(Q)-len(distinct)
            if not distinct:
                front[k]=([],Q[:0])
                continue
            terms=[items[i] for i in distinct]
            V=Q[distinct]
            if observe:observe(k,terms,V)
            grade(terms,V,k)
            if self.rule=='random':scores=self.rng.random(len(V))
            elif self.rule=='error':scores=-np.abs(V-y).mean(1)
            elif self.rule=='fit':scores=(V==y).sum(1)*256-np.abs(V-y).mean(1)
            else:scores=self.model.score(V,y)
            idx=np.argsort(-scores,kind='stable')[:width]
            front[k]=[terms[i] for i in idx],V[idx]
            layers[k]=front[k][0]
            self.work['retained']+=len(idx)
            self.work['ranked']+=len(V)
        self.layers=layers
        self.preferred=sorted(winners,key=lambda z:(-z[0],z[1],z[2],str(z[3])))[:24]
        self.work['ticks']+=(self.work['cartesian']+self.work['replayed_nodes']-self.work['previous'])*len(x)
        self.work['previous']=self.work['cartesian']+self.work['replayed_nodes']
        self.cpu+=process_time()-t
        return self.preferred[0][-1]
