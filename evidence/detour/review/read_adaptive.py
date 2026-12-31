"""Public entropy-menu replay and support of the panel's adaptive trajectories."""
import argparse
from collections import Counter
import ctypes as ct
from pathlib import Path
from random import Random
import numpy as np
if __package__:
    from . import read_detour as p,read_orders
else:
    import read_detour as p,read_orders

check=p.check
SPLIT=[[2]+[2,0,3,1]*3+[2,2,3,1]*2+[2,2,3,0],[0]+p.IDENTITY]
DIRECT=[[0]+p.IDENTITY,[0]+[0,0,0,0,0,2,0,0,0,3,0,0,1,0,0,0,1,1,0,0,1,2,0,0]]
TIMES=(16,20,24,32)


def reachable():
    cols=np.array(SPLIT[0][1:]).reshape(6,4)
    edges={(j,v) for row in cols for j,v in enumerate(row)}
    check(not any((b,a) in edges for a,b in edges),'separator arcs')
    states={(2,3)}
    for _ in range(9):
        states={(int(c[u]),int(c[v])) for c in cols for u,v in states}
    check((0,1) not in states,'short separation')
    return states


def choose(bank):
    if len(bank)<3:
        return 0,dict(draws=0,method='first')
    rng=Random(7320486)
    n=min(2048,65536//len(bank))//2*2
    fields=np.zeros((n,4,25),int)
    for j in range(n):
        for i in range(4):
            if j%2:
                fields[j,i,1:]=[rng.randrange(4) for _ in range(24)]
            else:
                fields[j,i,1:]=np.ravel([rng.sample(range(4),4) for _ in range(6)])
        fields[j,0,0]=rng.randrange(4)
    answers=np.stack([p.trajectory(spec,fields)[:,-1] for spec in bank])
    totals=np.zeros(len(bank),int)
    for v in range(4):
        m=answers==v
        totals+=m@m.sum(0)
    return int(totals.argmax()),dict(draws=n,method='agreement',votes=totals.tolist())


def native(path):
    lib=ct.CDLL(str(path.resolve()))
    lib.verify.argtypes=[ct.c_void_p]*4
    lib.verify.restype=ct.c_int
    return lib


def direct(t,y,count):
    h=t['y'][0][0]
    pool=([[0,[]]] if h<2 else [])+[[0,[j]] for j in range(6)]
    checks=0
    out={}
    for i in range(3,32):
        gen=Random(829318+i)
        x=DIRECT if i==3 else [[gen.randrange(4) for _ in range(25)] for _ in range(2)]
        forecast=Counter()
        remain=[]
        for spec in pool:
            u,v=map(int,p.predict(spec,[x])[0])
            forecast[4*u+v]+=1
            checks+=1
            if [u,v]==y[i].tolist():
                remain.append(spec)
        check(x==t['x'][i] and t['events'][i]==dict(phase='short',n=i,before=t['seals'][i],
              forecast=[forecast[j] for j in range(16)]) and len(remain)==1,'short forecast')
        pool=remain
        if i+1 in TIMES:
            work=dict(short=True,complete=True,count=1,short_evaluations=checks,
                      verified=i+1,offset=h)
            out[str(i+1)]=dict(bank=pool,work=work,winner=pool[0])
    check(t['work']==dict(orders=32,moves=1696,complete=True,count=1,short=True,
                          short_evaluations=2*checks),'direct cost')
    count.update(direct=1,short_forecasts=29,short_evaluations=2*checks)
    return out


def dynamic(t,y,lib,count):
    x=np.array(t['x'],'u1')
    logs=np.zeros((32,28),'u8')
    data=np.zeros((32,256,10),'u1')
    check(y.shape==(32,2) and x.shape==(32,2,25) and
          all(q.flags.c_contiguous for q in (x,y,logs,data)),'bounds')
    code=lib.verify(*[q.ctypes.data for q in (x,y,logs,data)])
    check(code==0,('adaptive trajectory',code))
    complete=[]
    for i in range(3,32):
        row=logs[i].tolist()
        decision=dict(n=i,before=t['seals'][i],forecast=row[:16],selected=row[16],
                      phase='directional' if row[19] else 'joint',
                      offers=row[17],sample=row[18],stored=row[20])
        check(t['events'][i]==decision and row[20]==logs[i-1,21],'decision')
        if row[21]==1 and not row[22]:
            complete.append(i+1)
    count.update(dynamic=1,menu_orders=int(logs[-1,26]),simulated=int(logs[-1,27]),
                 tested=int(logs[-1,24]),dynamic_forecasts=29)
    count['last_identified']=max(count['last_identified'],min(complete))
    out={}
    for n in TIMES:
        size,primary,expanded,tested,steps,offers,evals=logs[n-1,21:].tolist()
        check(not primary and 1<=size<=256,'measured support exceeds verification scope')
        work=dict(primary=primary,stored=size,directional_orders=steps,expanded=expanded,
                tested=tested,menu_orders=offers,menu_evaluations=evals,
                reserved_key_bytes=8*max(6**9,expanded),count=size,primary_generated=6**9,
                complete=True,short=False)
        if n==32:
            check(t['work']==dict(work,orders=32,moves=1696),'buyer counters')
        bank=[[w[0],w[1:]] for w in data[n-1,:size].tolist()]
        check(all(np.array_equal(p.predict(q,t['x'][:n]),y[:n]) for q in bank),'admissible')
        index,choice=choose(bank)
        work.update(menu_orders=0,menu_evaluations=0,offset=t['y'][0][0],verified=n,
                    offered=bank,full_bank=True,selected=index,choice=choice,
                    decision_evaluations=choice['draws']*len(bank))
        out[str(n)]=dict(bank=bank,work=work,winner=bank[index])
    return out


def audit(t,fit,lib,stats):
    spec,_=read_orders.audit(t,'rival')
    h=t['y'][0][0]
    y=np.ascontiguousarray((np.array(t['y'])-h)%4,'u1')
    check(t['x'][2]==SPLIT and t['extra_moves']==0 and fit['sha']==t['sha']
          and len(t['events'])==32,'active controls')
    for i,kind in enumerate(('opening','opening','separate')):
        check(t['events'][i]==dict(n=i,before=t['seals'][i],phase=kind),'fixed events')
    if y[2].tolist()==[0,1]:
        out=direct(t,y,stats)
    else:
        check(tuple(map(int,y[2])) in reachable(),'reachable')
        out=dynamic(t,y,lib,stats)
    for n in TIMES:
        v=out[str(n)]
        check(spec in v['bank'],'truth omitted')
        stats['singleton_'+str(n)]+=int(len(v['bank'])==1)
        if n in (16,32):
            for name in ('rival','identity'):
                arm=fit['arms'][name+('-cold' if n==32 else '')]
                check(arm['spec']==v['winner'] and p.pack(arm['work'])==p.pack(v['work']),
                      ('solver ledger',name,n))
                stats.update(fits=1)
    return out


def run(root,lib):
    t=p.read(root,'buy-rival')
    a=p.read(root,'challenge-rival')
    stats=Counter()
    problematic=[]
    payload=[]
    for tape,fit in zip(t,a,strict=True):
        try:
            out=audit(tape,fit,lib,stats)
            payload.append(out)
            if len(out['16']['bank'])==2:
                left,right=out['16']['bank']
                x=tape['x']
                vs=np.stack([p.predict(q,x) for q in (left,right)])
                j=int(np.flatnonzero((vs[0]!=vs[1]).any(1))[0])
                check(j>=16,'early disagreement')
                page=p.goals(tape['g'])
                diff=p.trajectory(left,page)[:,-1]!=p.trajectory(right,page)[:,-1]
                problematic.append(dict(g=tape['g'],k=tape['k'],order=j+1,
                  page_sha=p.sig(x[j]),raw_pairs=vs[:,j].tolist(),offset=fit['arms']['rival']['work']['offset'],
                  equal_mass=True,different_goals=diff.reshape(2,128).sum(axis=1).tolist(),
                  selected=out['16']['work']['selected']))
        except Exception as err:
            raise ValueError((tape['g'],tape['k'])) from err
    return dict(stats=stats,ambiguity=problematic,support_digest=p.sig(payload),
                separator=sorted(reachable())),payload


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('lib',type=Path)
    ap.add_argument('--root',type=Path,default=p.ROOT)
    ap.add_argument('--export',type=Path)
    args=ap.parse_args()
    report,all_rows=run(args.root,native(args.lib))
    if args.export:
        args.export.write_bytes(p.pack(all_rows))
    print(p.pack(report).decode())
