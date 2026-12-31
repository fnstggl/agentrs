"""Independent fixed library and service ledger from a single MT stream."""
from collections import Counter,defaultdict
from pathlib import Path
from functools import lru_cache
import argparse
import numpy as np
if __package__:
    from . import read_deploy as d
else:
    import read_deploy as d
m=d.m
check=m.check
TIMES={k:(4,8,16,32) for k in ('fresh','increment','cache')}
TIMES.update(final=(32,),early=(0,1,2))


@lru_cache(maxsize=1)
def library():
    stream=np.random.RandomState(12007)
    return (stream.randint(0,2**32,size=(2048,8),dtype=np.uint32)%45).astype('<i4')


def outputs(x):
    p=library()
    return np.concatenate([m.batch(c,q,x) for c in (0,1) for q in np.array_split(p,8)])


def sums(f,y):
    return np.column_stack([((f-v)**2).sum((1,2)) for v in (y,-y)]).astype('<i4')


def decide(t,features,n,method,state):
    if n<4:
        return [0,[]],{},b''
    x=np.asarray(t['x'][:n])
    y=np.asarray(t['y'][:n],dtype='i2')
    keys=d.signed_error(np.equal(x[None],np.arange(10)[:,None,None]),y).tolist()
    i=min(range(10),key=lambda i:(keys[i][1]>0,keys[i][0],i))
    if keys[i][1]==0:
        return [i,[]],dict(keys=keys),b''
    packed=library().tobytes()
    full=sums(features[:,:n],y)
    start=0
    if len(state)>len(packed):
        start=int.from_bytes(state[65536:65540],'little')
        check(state[:65536]==packed and state[65540:65572].hex()==
              m.sig([t['x'][:start],t['y'][:start]]),'memo prefix')
        prior=np.frombuffer(state,dtype='<i4',offset=65572).reshape(-1,2)
        check(np.array_equal(full,prior+sums(features[:,start:n],y[start:])),'additivity')
    elif state:
        check(state==packed,'catalog')
    idx=int(np.argmin(full)//2)
    chosen=[[idx//2048]*8,library()[idx%2048].tolist()]
    data=b''
    if method in ('cache','increment'):
        data=packed
        if method=='increment':
            data+=n.to_bytes(4,'little')+bytes.fromhex(m.sig([t['x'][:n],t['y'][:n]]))+full.tobytes()
    bill=dict(keys=keys,start=start,used=n-start,index=idx,scores=full[idx].tolist(),
              totals=m.sig(full.tobytes()),catalog=m.sig(packed))
    return chosen,bill,data


def service(root):
    cases=[m.read(root,z) for z in ('buy-count','base-count','service','grade-service')]
    shared=cases[0][0]['x']
    all_values=outputs(shared)
    totals=defaultdict(Counter)
    stats=Counter()
    for t,base,data,grades in zip(*cases,strict=True):
        ref,sign=d.o.verify(t)
        check(shared==t['x'] and t['sha']==base['sha']==data['sha']==grades['sha'],'service links')
        check(data['methods'].keys()==grades['arms'].keys()==TIMES.keys(),'service arms')
        goal=m.goals(t['g'])
        gold=m.simulate(ref,goal)*sign
        memo={}
        parity={}
        for method,points in TIMES.items():
            calls=data['methods'][method]
            results=grades['arms'][method]
            check(calls.keys()==results.keys()==set(map(str,points)),'caps')
            state=b''
            fees=[]
            heads=[]
            for n in points:
                release=calls[str(n)]
                measured=results[str(n)]
                wanted,work,new=decide(t,all_values,n,method,state)
                check((release['spec'],release['work'])==(wanted,work),'decision')
                check(release['pre']==m.sig(state) and release['post']==m.sig(new)
                      and release['storage']==len(new),'stored bytes')
                state=new
                check(release['prefix']==m.sig([t['x'][:n],t['y'][:n]]),'lock')
                fees.append(release['build'])
                check(release['cost']==m.total(*fees) and measured['cumulative']==m.total(
                    release['cost'],*heads,measured['fee']) and measured['moves']==14*n,'cumulative')
                proof=(release['raw'],work.get('totals'))
                check(parity.setdefault(n,proof)==proof,'service parity')
                if n in (16,32):
                    check(release['raw']==base['arms']['library'+('-cold' if n==32 else '')]['raw'],
                          'panel bytes')
                paid,f=d.evaluate(t,release,goal,memo,stats)
                v=d.grade(t,release,n,paid,f,gold,measured,stats,heads)
                heads.append(measured['fee'])
                stats.update(releases=1)
                agg=totals[f'{method}/{n}']
                agg.update(n=1,hits=v[0],skip_hits=v[0]*int(t['k']=='Skip'),
                           edit_hits=v[0]*int(t['k']=='Edit'),cpu=measured['cumulative']['cpu'],
                           violations=v[4],rows=work.get('used',0),catalog=int(bool(wanted[1])))
                agg['max_storage']=max(agg['max_storage'],len(new))
    return dict(catalog=m.sig(library().tobytes()),totals=totals,stats=stats)


def fixed_check(root,buyers):
    counts={}
    for name in buyers:
        count=Counter()
        old=f=None
        for t,issued in zip(m.read(root,'buy-'+name),m.read(root,'base-'+name),strict=True):
            for n,q in ((16,'library'),(32,'library-cold')):
                arm=issued['arms'][q]
                if 'terminal' not in arm['work']:
                    count.update(indicator=1)
                    continue
                if t['x']!=old:
                    old=t['x']
                    f=outputs(old)
                    count.update(unique_runs=1)
                z=sums(f[:,:n],np.asarray(t['y'][:n],dtype='i2')).min(1).reshape(2,2048)
                for j,row in enumerate(arm['work']['terminal']):
                    best=int(z[j].argmin())
                    check(row[:10]==[j,*library()[best].tolist(),int(z[j,best])],'full library')
                    count.update(terminal=1,hypotheses=2048)
        counts[name]=count
    return counts


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    ap.add_argument('--buyers',nargs='+',default=m.BUYERS)
    args=ap.parse_args()
    print(m.pack(dict(fixed=fixed_check(args.root,args.buyers),service=service(args.root))).decode())
