"""Reconstruct the fourth probe bank, prefixes and chosen probabilities."""
from collections import Counter
from itertools import product
import json
from pathlib import Path
import sys
import numpy as np
if __package__:
    from . import joint_selection as audit
else:
    import joint_selection as audit
s,p,h,require=audit.s,audit.p,audit.h,audit.require


def proposals():
    yield from s.START
    yield [2,3]
    yield [3,4]
    bits=[9+16*k+d for k,d in product(range(5),(0,3))]
    for lo,hi in product(range(2),(2,3)):
        for mask in range(1,1024):
            if mask.bit_count()<=4:
                yield [lo,hi]+[v for i,v in enumerate(bits) if 1<<i&mask]
    random=np.random.Generator(np.random.PCG64(52010419)).integers
    for index in range(16000):
        count=index%3
        current=[(index//6)&1,2+(index//3)%2][:count]
        n=int(random(max(3,count+2),7))
        if index%24<12:
            way=[0]+([3] if n-count>=4 else [])+[2,1]+([] if count==2 else [0])
            for src,dst in list(zip(way,way[1:]))[:n-count]:
                flip=int(random(2))
                pair=4*dst+src if flip else 4*src+dst
                current.append(8+16*int(random(5))+pair)
        while len(current)<n:
            src=int(random(4))
            dst=[i for i in range(4) if i!=src][int(random(3))]
            current.append(8+16*int(random(5))+4*src+dst)
        yield current


def bank():
    options=list(proposals())
    first={}
    for word,key in zip(options,np.packbits(p.designs(options),axis=1),strict=True):
        s.validate(word)
        first.setdefault(key.tobytes(),word)
    pool=list(first.values())[:3072]
    raw=b''.join(bytes([len(w),*w]).ljust(11,b'\0') for w in pool)
    counts=dict(bank_sha256=s.sha(raw),bank_draws=len(options),bank_unique=len(first),
                bank_size=len(pool),bank_truth_tests=len(options)*1058)
    return pool,counts


def verify(folder):
    pool,counts=bank()
    steps=json.loads((folder/'tapes-challenge-setup.json').read_bytes())
    require(all(q['detail'][k]==u for q in steps for k,u in counts.items()),'menu commitment')
    tapes=h.read(folder,'tapes','challenge')
    errors=[]
    stats=Counter()
    for record in tapes.values():
        x,y=h.check_tape(record)
        z=p.designs(x)
        for j,trace in enumerate(record['data']['events']):
            mass,bins,_=p.exact(z[:j],y[:j])
            mode=audit.distribution(z[:j],y[:j],mass)
            errors.extend(abs(a-b) for a,b in zip(mode,trace['posterior'],strict=True))
            errors.append(abs(p.mean(z[j],mass,bins)-trace['p']))
            selected=trace['id']
            require(0<=selected<3072 and pool[selected]==x[j] and selected in trace['short']
                    and x[:j].count(x[j])==trace['repeat'],'selection')
            require(trace['observations']==j and trace['assignments']==1058*18 and
                    trace['observation_tests']==j*1058 and trace['prior_models']==1058
                    and trace['head_slots']==(j+1)**2,'prefix')
            if j<2:
                require(selected==j and trace['gain'] is None and trace['evaluated']==1
                       and trace['coarse']==trace['refined']==trace['products']==0,'opening')
            else:
                n=trace['refined']
                require(trace['coarse']==trace['evaluated']==3072 and trace['active']==128 and
                        trace['coarse_rank']==96 and n==min(128,trace['contenders'])
                        and trace['kernel_goals']==98304 and trace['contenders']==n+trace['unresolved']
                        and len(set(trace['short']))==len(trace['short'])==n and
                        all(0<=a<3072 for a in trace['short']),'shortlist')
                require(trace['products']==3072*(1058*96+128**2)+n*1058**2,'work')
                stats['unresolved']+=trace['unresolved']
                stats['truncated']+=int(trace['unresolved']>0)
                stats['largest_gap']=max(stats['largest_gap'],trace['gap'])
            for k in ('observations','observation_tests','assignments','evaluated','products',
                      'refined','coarse'):
                stats[k]+=trace[k]
            stats['decisions']+=1
    require(max(errors)<1e-12,'posterior')
    return dict(menu=counts,work=stats,max_error=float(max(errors)))


if __name__=='__main__':
    print(s.canonical(verify(Path(sys.argv[1]) if len(sys.argv)>1 else Path('joints'))).decode())
