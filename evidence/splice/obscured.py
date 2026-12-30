"""Method fixtures. Only rows cross into inference. Encoded programs expose no head."""
from dataclasses import dataclass
from itertools import product
from random import Random
from collections import Counter
from lab.graph import check,Program
from work.route import canonical,digest
from splice.inverse import build

A=3
LAWS=('iid3','iid4','copy')


@dataclass(frozen=True)
class Host:
    move:tuple
    label:tuple
    initial:int=0

    def ask(self,word):
        state=self.initial
        for x in word:
            state=self.move[A*state+x]
        return self.label[state]

    def reference(self):
        # Relabel reset as zero. The emitted graph contains the update only.
        order=list(range(len(self.label)))
        order[0],order[self.initial]=order[self.initial],0
        table=[order.index(self.move[A*i+x]) for i in order for x in range(A)]
        return artifact(table),[self.label[i] for i in order]


def environment(rng,law):
    check(law in LAWS)
    if law=='copy':
        events=[0,1,2]
        rng.shuffle(events)
        table=[]
        kind=rng.randrange(4)
        flip=rng.randrange(2)
        labels=[]
        for left,right in product(range(2),repeat=2):
            labels.append(flip^int((left,right,left==right,left&right)[kind]))
            for event in events:
                u,v=((1-left,right),(left,left),(0,0))[event]
                table.append(2*u+v)
        return Host(tuple(table),tuple(labels),rng.randrange(4))
    s=int(law[-1])
    return Host(tuple(rng.randrange(s) for _ in range(s*A)),
                tuple(rng.randrange(2) for _ in range(s)))


def words(rng,n=32):
    out=[(x,) for x in rng.sample(range(A),A)]
    while len(out)<n:
        if (len(out)-A)%2==0:
            word=rng.choice([w for w in out if len(w)<8])+(rng.randrange(A),)
        else:
            word=tuple(rng.randrange(A) for _ in range(rng.randint(2,8)))
        if word not in out:
            out.append(word)
    return out[:n]


def draw(split,law,index):
    key=f'splice/{split}/{law}/{index}'
    host=environment(Random(key+'/device'),law)
    rng=Random(key+'/words')
    paid=words(rng)
    used=set(paid)
    goals=[]
    for n in range(64):
        while True:
            k=rng.randint(2,8) if n<32 else rng.randint(9,14)
            q=tuple(rng.randrange(A) for _ in range(k))
            if q not in used:
                break
        goals.append(q)
        used.add(q)
    return host,[[w,host.ask(w)] for w in paid],goals


def step(table,w):
    v=0
    for x in w:
        v=table[A*v+x]
    return v


def artifact(table):
    check(type(table) is list and len(table)%A==0 and A<=len(table)<=16*A)
    return build(table if len(table)>A else table+[0]*A,max(2,len(table)//A),A).dump()


def majority(n,features,labels):
    check(len(features)==len(labels)>0)
    votes=[0]*n
    seen=[0]*n
    for k,y in zip(features,labels,strict=True):
        check(0<=k<n and type(y) is int and y in (0,1))
        votes[k]+=2*y-1
        seen[k]+=1
    fallback=sum(votes)>0
    return [int(v>0 if m else fallback) for v,m in zip(votes,seen,strict=True)]


def refit(raw,rows,goals):
    vm=Program.load(raw)
    check(raw==vm.dump())
    states=[vm.run(w)[-1] for w,y in rows]
    head=majority(16,states,[y for w,y in rows])
    return [head[vm.run(w)[-1]] for w in goals]


def floor(features,truth):
    c=Counter(zip(features,truth,strict=True))
    return sum(min(c[z,0],c[z,1]) for z in set(features))


def witness(rows):
    # Two measured histories, same current bit, a common nonempty
    # continuation and two different measured terminal replies.
    labels={tuple(w):y for w,y in rows}
    groups={}
    for w,y in labels.items():
        for t in range(1,len(w)):
            p=w[:t]
            if p in labels:
                row=groups.setdefault((w[t:],labels[p]),{})
                row[y]=min(p,row.get(y,p),key=lambda z:(len(z),z))
    options=[(len(q),len(p[0])+len(p[1]),p[0],p[1],q) for (q,_),p in groups.items() if len(p)>1]
    return min(options)[2:] if options else None


def verify_case(law,i):
    host,rows,goals=draw('check',law,i)
    check(len(set([w for w,y in rows]+goals))==96)
    raw,decode=host.reference()
    vm=Program.load(raw)
    check(all(decode[vm.run(w)[-1]]==host.ask(w) for w in goals+[w for w,y in rows]))
    truth=[host.ask(w) for w in goals]
    summary=dict(law=law,index=i,sha=digest(canonical([rows,goals,truth])),
            last_floor=floor([w[-1] for w in goals],truth),
            true_refit_floor=floor([vm.run(w)[-1] for w in goals],truth),
            data=[])
    for n in (16,32):
        batch=rows[:n]
        code=[artifact([0]*A),artifact(list(range(A))*A),
              artifact([(s%A)*A+x for s in range(A*A) for x in range(A)]),raw]
        # Single events in the last-two fit use an implicit left zero.
        hits=[sum(u==v for u,v in zip(refit(c,batch,goals),truth,strict=True)) for c in code]
        summary['data'].append(dict(n=n,events=sum(len(w) for w,y in batch),
                immediate=floor([w[-1] for w,y in batch],[y for w,y in batch]),
                witness=witness(batch),hits=hits))
    return summary


if __name__=='__main__':
    print(canonical([verify_case(k,i) for k in LAWS for i in range(12)]).decode())
