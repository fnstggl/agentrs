"""Independent released-body, feature, sign and fee readback."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import numpy as np
if __package__:
    from .read_world import HERE,DEFAULT,archive,eligible,fit,losses,require,sha,targets,witness
    from .read_machine import inspect
else:
    from read_world import HERE,DEFAULT,archive,eligible,fit,losses,require,sha,targets,witness
    from read_machine import inspect


ROSTER={'base':('old','simple','library','random','consensus','minimum','identity','pooled-medoid','whole','whole-minimum'),
        'alt':('rival','medoid','peak')}
UTILITY=np.maximum(0,4-np.abs(np.arange(17)[:,None]-np.arange(17)))


def capacity(raw,target):
    # Any deterministic real decoder can be replaced by an integer one.
    # These piecewise linear utilities attain a maximum at a breakpoint.
    actual=np.abs(target)
    require(np.max(raw)<=16 and np.min(raw)>=0 and np.max(actual)<=16)
    table=np.bincount(17*raw+actual,minlength=289).reshape(17,17)
    return int((table@UTILITY).max(axis=1).sum())


def score(t,v,detail,d,paid,raw,target,stats):
    require(set(detail)=={'artifact','prefix','head','fee','execution','hits',
                           'exact','features','strata','q','ok'})
    require(detail['artifact']==v['sha']and detail['prefix']==sha([t['x'][:d],t['y'][:d]]))
    sign,cost=fit(paid[:d],t['y'][:d])
    require(type(detail['head'])is int and sign==detail['head'],'orientation')
    require(detail['features']==raw.astype('u1').tobytes().hex(),'feature bytes')
    price=losses(target,raw*sign).reshape(2,256)
    hits=(4-price).sum(axis=1)
    require(detail['strata']==hits.tolist()and type(detail['hits'])is int)
    require(detail['exact']==(price==0).sum(1).tolist())
    require(detail['hits']==int(hits.sum()))
    valid=eligible(v['cost'],detail['fee'])and t['ok']
    eligible(detail['execution'])
    require(valid is detail['ok'],'eligibility')
    value=float(hits.sum()/2048)if valid else 0.
    require(value==detail['q'],'grade')
    stats['ties']+=int(cost[0]==cost[1])
    stats['reversed']+=int(sign<0)
    stats['grades']+=1
    stats['miss']+=int(not valid)
    stats['max_cpu']=max(stats['max_cpu'],v['cost']['cpu']+detail['fee']['cpu'])
    stats['max_kib']=max(stats['max_kib'],v['cost']['kib'],detail['fee']['kib'])
    return sign,value,cost


def audit(root,stage,buyer):
    if __package__:
        from .read_tape import verify
    else:
        from read_tape import verify
    stream=[archive(root,t+'-'+buyer) for t in ('buy',stage,'grade-'+stage)]
    stats=Counter()
    cells=defaultdict(list)
    seen=set()
    entries=[]
    expected=None
    for t,z,g in zip(*stream,strict=True):
        s,rev=verify(t,buyer)
        tests,target,gd=targets(t['g'],s,rev)
        require(t['sha']==z['sha']==g['sha'] and gd==g['goals'],'linkage')
        eligible(g['cost'])
        require(set(g['extras'])==({'oracle'}if stage=='base'else set()))
        require(set(z['arms']).isdisjoint(g['extras']))
        if stage in ROSTER:
            require(set(z['arms'])=={m+tail for m in ROSTER[stage]for tail in ('','-cold')})
        arms=z['arms']|g['extras']
        if expected is None:expected=sorted(arms)
        require(expected==sorted(arms)==sorted(g['arms']))
        checked={}
        for name,v in arms.items():
            n=32 if name.endswith('-cold')else 16
            spec=v['s']
            if name=='oracle':
                require(spec==s)
            else:
                require(v['prefix']==sha([t['x'][:n],t['y'][:n]]),'paid prefix')
            if name in ('old','old-cold'):
                require(spec==DEFAULT)
            if name.startswith('identity'):
                peer=z['arms'][name.replace('identity',z['audit'])]
                require(dict(v,cost=peer['cost'])==peer,'identity artifact')
            j=v['sha']
            if j not in checked:
                trials,paid,raw=inspect(v,t['x'],tests)
                if j not in seen:
                    stats['state_inputs']+=trials
                    seen.add(j)
                checked[j]=v,paid,raw,capacity(raw,target),witness(s,spec)
            body,paid,raw,cap,word=checked[j]
            require(all(v[k]==body[k]for k in ('bytes','cells','charge','s','raw','nodes')))
            if name=='oracle':
                require(np.array_equal(raw*rev,target),'reference')
            for k in ('nodes','cells','charge','bytes'):
                stats['max_'+k]=max(stats['max_'+k],v[k])
            stats['programs']+=1
            readings=g['arms'][name]
            require(set(readings)==({'16','32'}if n==16 else {'32'}))
            if n==16:
                require(readings['16']['features']==readings['32']['features'])
                stats['head_changes']+=int(readings['16']['head']!=readings['32']['head'])
            for tag,detail in readings.items():
                d=int(tag)
                h,q,cost=score(t,v,detail,d,paid,raw,target,stats)
                require(detail['hits']<=cap,'free readout')
                separator=[3]if rev!=h else word
                require(separator or detail['hits']==2048,'clean equivalence')
                exact=int(not separator)
                stats['all_words']+=exact
                stats['perfect_sample_only']+=int(bool(separator)and detail['hits']==2048)
                if name.startswith('identity'):
                    other=g['arms'][name.replace('identity',z['audit'])][tag]
                    require(all(detail[k]==other[k]for k in ('features','head','hits','q','artifact')))
                cells[t['k']+' '+name+' '+tag].append([q,cap/2048,*detail['strata'],*detail['exact'],
                         int(q>=.90),exact,int(detail['hits']==2048)])
                entries.append([t['g'],t['k'],name,d,j,h,cost,detail['hits'],q,separator])
    stats['distinct']=len(seen)
    rows={}
    for key,a in cells.items():
        require(len(a)==8)
        cols=list(zip(*a))
        rows[key]=[sum(col)/8 for col in cols[:2]]+[sum(col)for col in cols[2:]]
    return dict(stats=stats,arms=expected,digest=sha(entries),summary=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    p.add_argument('stage')
    p.add_argument('buyers',nargs='+')
    a=p.parse_args()
    print(json.dumps({b:audit(a.root,a.stage,b)for b in a.buyers},sort_keys=True,separators=(',',':')))
