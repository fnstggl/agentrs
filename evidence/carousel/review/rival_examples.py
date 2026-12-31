"""Separate synthetic exercises for the carousel column solver."""
from hashlib import sha256
import json
import random
import resource
import time
if __package__:
    from . import rival as r
else:
    import rival as r


def digest(z):
    return sha256(json.dumps(z,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def observed(m,rows,w):
    loc=list(range(0,12,2))
    delay=set()
    for j in w[:-1]:
        proposals=[(p+(0 if not j or i in delay else rows[i][j-1]))%13 for i,p in enumerate(loc)]
        clash={i for i,x in enumerate(proposals) if proposals.count(x)>=2}
        if m==1:
            for i in clash:
                proposals[i]=loc[i]
        if m==2: delay=clash-delay
        loc=proposals
    return sum((v-w[-1])%13<4 for v in loc)


def synthetic(seed):
    gen=random.Random(seed)
    return [[gen.randrange(-1,2) for _ in range(7)] for _ in range(6)]


def dual(seed):
    gen=random.Random(seed)
    for i in range(42): gen.randrange(-1,2)
    out=[[0]*6,[0]*5+[9]]
    for i in range(30):
        options=gen.sample(range(1,8),2)
        out.append([gen.choice(options) for j in range(5)]+[gen.randrange(13)])
    return out


def exercise(seed,m,design='active',control=False):
    target=[m,synthetic(seed)] if not control else [0,[[1,-1,1,-1,1,-1,0]]*6]
    d=seed%7 if not control else seed%2
    x=[];y=[];commits=[]
    def ask(q):
        assert len(q)==6 and all(v in range(8) for v in q[:5]) and q[5] in range(13)
        commits.append(digest([x,y,q]))
        x.append(q)
        response=(observed(*target,q)+d)%7
        y.append(response)
        return response
    receipt=dict(seed=seed,mode=m,design=design,control=control,offset=d,target=digest(target),fits=[])
    if design=='active':
        start=time.process_time()
        orders=r.buyer(ask)
        receipt['buyer_cpu']=time.process_time()-start
        assert orders['x']==x and orders['y']==y
        assert commits==[rec['before'] for rec in orders['events']]
        assert all(sum(e['forecast'])==384 for e in orders['events'][2:])
        receipt['buyer_seal']=digest(orders)
        receipt['work']=orders['work']
    else:
        for q in dual(seed):ask(q)
    assert len(x)==len(y)==32
    receipt['tape']=digest([x,y])
    g=random.Random(7386921+seed)
    jobs=[[g.randrange(8) for _ in range(n)]+[g.randrange(13)] for n in (8,11) for _ in range(256)]
    truth=[observed(*target,z) for z in jobs]
    for n in (16,32):
        start=time.process_time()
        decision,work=r.solve(x[:n],y[:n])
        lock=dict(n=n,cpu=time.process_time()-start,work=work)
        if decision is not None:
            for label,program in (('medoid',work['medoid']),('chosen',decision)):
                prior=[observed(*program,v) for v in x[:n]]
                counts=[sum((z+h)%7==obs for z,obs in zip(prior,y)) for h in range(7)]
                head=counts.index(max(counts))
                assert d==head and (label!='medoid' or counts[head]==n)
                assert counts[head]==work['hits' if label=='chosen' else 'medoid_hits']
                hits=[int(observed(*program,z)==u) for z,u in zip(jobs,truth,strict=True)]
                lock[label]=dict(spec=program,shift=head,paid=counts[head],correct=program==target,
                                  fresh=[sum(hits[:256]),sum(hits[256:])])
        receipt['fits'].append(lock)
    receipt['peak_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return receipt


def run():
    out=[exercise(k,m) for k in range(53473,53477) for m in range(3)]
    out.extend(exercise(k,0,control=True) for k in (80546,80547))
    out.extend(exercise(k,m,'dual') for k in (44121,44122) for m in range(3))
    return out


if __name__=='__main__':
    print(json.dumps(run(),sort_keys=True,separators=(',',':')))
