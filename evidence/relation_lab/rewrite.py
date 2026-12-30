"""Bound, compose and test learned anonymous expressions. No access to tasks."""
from abstract import *
from policy import information,options

import time
from pathlib import Path
import sys

def frozen(g):
    return tuple(tuple(tuple(a) for a in clause) for clause in g)

def derive(g,i,j,weights):
    # Replace input i by weights[0]*i + weights[1]*j at EVERY use.
    c,d=weights
    out=[]
    for clause in g:
        atoms=[]
        for a in clause:
            v=list(a)
            v[j]=d*v[i]
            v[i]*=c
            if (min(v[:-1])>=0 and sum(v)>0) or (max(v[:-1])<=0 and sum(v)<0):break
            atoms.append(canonical(tuple(v)))
        else:out.append(tuple(sorted(set(atoms))))
    return minimal(out) if out else None

class Prior:
    def __init__(self):
        t=time.process_time()
        info=json.loads(Path('memory.json').read_text())
        self.roots=list(map(frozen,info['roots']))
        self.fs=list(map(tuple,info['fragments']))
        self.w=np.asarray(info['buy'])
        seen,_,self.bind=make(self.roots,[],0)
        self.first=tuple(seen)
        self.seconds=time.process_time()-t

class Search:
    def __init__(self,prior,mode='ordered'):
        self.prior=prior
        self.mode=mode
        self.bank={g:(0,None) for g in prior.first}
        self.expanded=set()
        self.bill=Counter()
        self.x=[]
        self.y=[]
        self.tab={}
        self.at={}
    def evaluate(self,gs,rows):
        self.bill['graphRows']+=len(gs)*len(rows)
        return eval_many(gs,rows)
    def add(self,x,y):
        if self.bank:
            ps=self.evaluate(list(self.bank),x)
            self.tab.update((g,self.tab.get(g,0)|(p<<len(self.x))) for g,p in zip(self.bank,masks(ps)))
        self.x.extend(x)
        self.y.extend(y)
        self.goal=truth(self.y)
        self.full=(1<<len(self.x))-1
    def score(self,g):
        e=(self.tab[g]^self.goal).bit_count()
        inv=int(e>len(self.x)/2)
        e=min(e,len(self.x)-e)
        return e,self.bank[g][0],size(g),g,inv
    def top(self):
        self.bill['sorted']+=len(self.bank)
        return sorted(self.score(g) for g in self.bank)
    def grow(self,n):
        top=self.top()
        if self.mode=='shuffle':Random(907+len(self.x)).shuffle(top)
        children={}
        # Work unit is expanding one bound parent, including discarded edits.
        count=0
        for loss,depth,_,g,pol in top:
            if count>=n:break
            if g in self.expanded or depth>=2:continue
            self.expanded.add(g)
            count+=1
            self.bill['expanded']+=1
            for i in used(g):
                for j in sorted(set(range(6))-set(used(g))):
                    for a,b in self.prior.fs:
                        for c,d in sorted({(a,b),(b,a)}):
                            self.bill['proposed']+=1
                            z=derive(g,i,j,(c,d))
                            if not z:
                                self.bill['invalid']+=1
                            elif z in self.bank or z in children:
                                self.bill['duplicate']+=1
                            else:children[z]=(depth+1,(g,i,j,c,d))
        if children:
            self.tab.update(zip(children,masks(self.evaluate(list(children),self.x))))
            self.bank.update(children)
        check(len(self.bank)-len(self.prior.first)==self.bill['proposed']-self.bill['invalid']-self.bill['duplicate'])
    def snapshot(self):
        e,depth,_,g,inv=self.top()[0]
        z=g
        history=[]
        while self.bank[z][1]:
            history.append(self.bank[z][1])
            z=self.bank[z][1][0]
        return dict(g=g,inv=inv,loss=e,depth=depth,trace=history,bill=dict(self.bill),support=len(self.bank))
    def offer(self,seed,mode):
        ranked=self.top()
        # Keep all tied explanations, including those that lose a simplicity tie.
        best=[t for t in ranked if t[0]==ranked[0][0]]
        group=ranked[:max(len(best),24)]
        gs=[g for l,d,s,g,i in group]
        # Preserve relative likelihoods and condition forecasts on paid evidence.
        score=np.array([-.45*l-.06*d-.005*s for l,d,s,g,i in group])
        self.parents=list(dict.fromkeys(a for g in gs for c in g for a in c))
        opts,bill=options(self,seed,64)
        # Test small coordinated changes too. Never use any teacher inputs.
        candidates=dict.fromkeys(opts)
        for x in product(range(1,4),repeat=6):
            if x in self.x or x in candidates:bill['duplicate']+=1
            else:
                candidates[x]=None
                bill['offered']+=1
        opts=list(candidates)
        _,f=information(self,gs,score,opts)
        p=self.evaluate(gs,opts)^np.array([r[-1] for r in group],dtype=np.uint8)[:,None]
        # Correct forecast orientation for every hypothesis, even with an empty output bin.
        probs=np.exp(8*(score-score.max()))
        u=(probs/probs.sum())@p
        v=p.mean(0)
        f[:,0]=u;f[:,1]=v;f[:,2]=u*(1-u);f[:,3]=v*(1-v);f[:,4]=p[0]
        f[:,10]=abs(u-v);f[:,12]=f[:,5]*v;f[:,13]=f[:,6]*v
        f[:,14]=f[:,3]*f[:,5];f[:,15]=f[:,2]*f[:,6]
        est=f@self.prior.w
        # Divide the current exact or minimum-error version space. Do not
        # let the training distribution rule out useful unseen compositions.
        votes=p[:len(best)].sum(0).astype(int)
        balance=np.minimum(votes,len(best)-votes)
        if mode=='entropy':j=int(balance.argmax())
        elif mode=='random':j=Random(seed).randrange(len(opts))
        else:
            useful=balance>=.95*balance.max()
            j=int(np.where(useful,est,-np.inf).argmax())
        bill.update(best=len(best),minority=int(balance[j]),maxMinority=int(balance.max()))
        i=next((i for i in range(1,len(gs)) if p[i,j]!=p[0,j]),1)
        self.bill.update({'offer_'+k:v for k,v in bill.items()})
        self.bill['buyExtraRows']+=len(gs)*(len(opts)+len(self.x))
        return dict(x=opts[j],count=len(opts),choice=j,two=[gs[0],gs[i]],bits=[int(p[0,j]),int(p[i,j])],
                    orientation=[group[0][-1],group[i][-1]],value=float(est[j]),bill=dict(bill))

def run(prior,v):
    mode,x,y,seed=v
    x=list(map(tuple,x))
    s=Search(prior)
    s.add(x,y)
    s.grow(16)
    s.grow(8)
    initial=s.snapshot()
    if mode=='blind':
        plan=Search(prior)
        plan.add(x,y)
        plan.grow(16)
        plan.grow(8)
    else:plan=s
    log=[]
    for j in range(8):
        info=plan.offer(seed+j,mode)
        send(['offer',info])
        reply=json.loads(sys.stdin.readline())
        if mode=='blind':
            plan.add([info['x']],[info['bits'][0]])
            plan.grow(8)
        s.add([info['x']],[reply])
        s.grow(8)
        log.append(s.snapshot())
    send(['lock',compile_graph(log[-1]['g'])])
    late,t=json.loads(sys.stdin.readline())
    s.add(list(map(tuple,late)),t)
    s.grow(16)
    return dict(initial=initial,log=log,late=s.snapshot(),imagined=plan.snapshot() if plan!=s else None)

def send(obj):
    print(json.dumps(obj,separators=(',',':')),flush=True)

if __name__=='__main__':
    prior=Prior()
    for line in sys.stdin:
        t=time.process_time_ns()
        r=run(prior,json.loads(line))
        r.update(cpu=time.process_time_ns()-t,setup=prior.seconds)
        send(['end',r])
