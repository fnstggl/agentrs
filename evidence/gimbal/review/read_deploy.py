"""Compare every submitted program and grade to independent public arithmetic."""
import argparse
from collections import Counter,defaultdict
import json
import math
from pathlib import Path
import numpy as np
if __package__:
    from .read_world import (D01,HERE,archive,eligible,goals,ols,quality,require,sha,signal)
    from .read_machine import Machine,lower
    from .read_tape import FIXED,verify
    from .read_alias import ceiling,witness
else:
    from read_world import (D01,HERE,archive,eligible,goals,ols,quality,require,sha,signal)
    from read_machine import Machine,lower
    from read_tape import FIXED,verify
    from read_alias import ceiling,witness

SCORE_KEYS={'artifact','prefix','fee','execution','head','hits','ok','features','strata','q'}


def close(a,b,tol):
    require(type(a) is list and len(a)==len(b) and all(type(x) in (int,float) for x in a))
    error=max(abs(u-v) for u,v in zip(a,b))
    require(math.isfinite(error) and error<=tol,'numerical discrepancy')
    return float(error)


def score(t,model,n,paid,raw,target,z,stats):
    require(set(z)==SCORE_KEYS and z['artifact']==model['sha'],'record')
    require(z['prefix']==sha([t['x'][:n],t['y'][:n]]),'head prefix')
    require(z['features']==raw.astype('<i2').tobytes().hex(),'D01 features')
    h=ols(paid[:n],t['y'][:n])
    delta=close(z['head'],h,2.e-11)
    stats['max_head_diff']=max(stats['max_head_diff'],delta)
    if h[0]==0:
        stats['zero_slope']+=1
    area,hits,q=quality(h[0]*raw+h[1],target)
    gap=close(z['strata'],area,2.e-8)
    stats['max_strata_diff']=max(stats['max_strata_diff'],gap)
    require(type(z['hits']) is int and hits==z['hits'],'hits within 0.25')
    require(0<=q<=1)
    eligible(z['execution'])
    ok=t['ok'] and eligible(model['cost'],z['fee'])
    require(z['ok'] is ok)
    if not ok:
        q=0.
    err=abs(z['q']-q)
    require(err<=2.e-11,'Q')
    stats['max_quality_diff']=max(stats['max_quality_diff'],err)
    stats['peak_cpu']=max(stats['peak_cpu'],model['cost']['cpu']+z['fee']['cpu'])
    stats['peak_kib']=max(stats['peak_kib'],model['cost']['kib'],z['fee']['kib'])
    stats['grades']+=1
    stats['misses']+=int(not ok)
    return q,h


def run(root,stage,b,checked):
    records=[archive(root,z+'-'+b) for z in ('buy',stage,'grade-'+stage)]
    stats=Counter()
    outcomes=defaultdict(list)
    rows=[]
    roster=None
    for t,f,r in zip(*records,strict=True):
        s,a,c=verify(t,b)
        g,k=t['g'],t['k']
        require(t['sha']==f['sha']==r['sha'],'tape')
        field=goals(g)
        tests=[[x.tolist(),(a*signal(s,x)[0]+c).tolist()]for x in field]
        require(r['goals']==sha(tests),'fresh goals')
        target=np.concatenate([np.ravel(y) for x,y in tests])
        latent=np.rint((target-c)/a).astype('i8')
        eligible(r['cost'])
        require(not (set(f['arms'])&set(r['extras'])))
        if stage=='base':
            expect=('old','library','random','consensus','identity','minimum','whole','whole-minimum')
            require(f['audit']=='consensus' and set(r['extras'])=={'oracle'})
            require(set(f['arms'])=={m+tag for m in expect for tag in ('','-cold')})
        elif stage=='hub':
            require(not r['extras'] and set(f['arms'])=={'hub','hub-cold'})
        elif stage=='beam':
            require(not r['extras'] and set(f['arms'])=={m+t for m in ('beam','peak','medoid')
                                                          for t in ('','-cold')})
        arms=f['arms']|r['extras']
        if roster is None:
            roster=sorted(arms)
        require(sorted(arms)==roster==sorted(r['arms']))
        cache={}
        for key,v in arms.items():
            h=v['sha']
            n=32 if key.endswith('-cold') else 16
            if key not in r['extras']:
                require(v['prefix']==sha([t['x'][:n],t['y'][:n]]),'fit prefix')
            measured=r['arms'][key]
            require(set(measured)==({'32'} if n==32 else {'16','32'}),'deadline')
            require(v['raw']==lower(v['s']) and h==sha(v['raw'].encode()),'canonical lowering')
            if h not in cache:
                vm=Machine(v['raw'])
                if h not in checked:
                    vm.proof(v['s'])
                    checked.add(h)
                    stats['new_graphs']+=1
                paid,raw=vm.release(t['x'],field,v['s'])
                limit=ceiling(raw,latent,a)
                separator=witness(s,v['s'],exhaust=True)
                require(separator or np.array_equal(raw,latent),'alias')
                cache[h]=vm.metadata,paid,raw,limit,len(separator)
            meta,paid,raw,limit,length=cache[h]
            require(all(v[name]==w for name,w in meta.items()),'charges')
            for name in ('charge','bytes','nodes','cells'):
                stats['peak_'+name]=max(stats['peak_'+name],meta[name])
            stats['artifacts']+=1
            stats['separator_'+str(length)]+=1
            stats['alias_diff_spec']+=int(length==0 and s!=v['s'])
            stats['finite_only']+=int(length>0 and np.array_equal(raw,latent))
            if key=='oracle':
                require(v['s']==s and v['raw']==lower(s) and np.array_equal(raw,latent),'oracle')
            if key=='old' or key=='old-cold':
                require(v['raw']==lower(D01),'literal')
            if n==16:
                require(measured['16']['features']==measured['32']['features'])
            for deadline,z in measured.items():
                d=int(deadline)
                q,head=score(t,v,d,paid,raw,target,z,stats)
                require(q<=limit+2.e-11,'scalar ceiling')
                if key.startswith('identity'):
                    peer=r['arms'][key.replace('identity',f['audit'])][deadline]
                    require(all(peer[p]==z[p] for p in ('artifact','head','features','hits','strata')))
                outcomes[k+' '+key+' '+deadline].append([q,limit,z['hits'],int(q>=.90),
                     int(s==v['s']),int(np.array_equal(raw,latent)),int(length==0)])
                rows.append([g,k,key,d,h,sha(z['features'].encode()),z['head'],z['hits'],z['q'],length])
        stats['distinct_in_tape']+=len(cache)
    require(all(len(v)==8 for v in outcomes.values()))
    means={}
    for name,rows8 in outcomes.items():
        columns=list(zip(*rows8))
        means[name]=[round(math.fsum(z)/8,10) for z in columns[:2]]+[sum(z) for z in columns[2:]]
    return dict(stats=stats,arms=roster,digest=sha(rows),summary=means)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    p.add_argument('stage')
    p.add_argument('buyers',nargs='*',default=FIXED)
    args=p.parse_args()
    print(json.dumps({b:run(args.root,args.stage,b,set()) for b in args.buyers},
        sort_keys=True,separators=(',',':')))
