"""Independent grading of canonical geometry artifacts."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import json
import math
import numpy as np
if __package__:
    from .read_tape import verify,FIXED
    from .read_world import HERE,D01,archive,eligible,fit,goals,quality,sha,signal,require
    from .read_focus import separate
    from .read_machine import lower,Machine
    from .read_exposure import upper
else:
    from read_tape import verify,FIXED
    from read_world import HERE,D01,archive,eligible,fit,goals,quality,sha,signal,require
    from read_focus import separate
    from read_machine import lower,Machine
    from read_exposure import upper


def score(t,v,measured,d,paid,raw,target,stats):
    require(set(measured)=={'artifact','prefix','head','fee','execution','ok','hits',
                            'features','strata','q'})
    h=fit(paid[:d],t['y'][:d])
    require(measured['prefix']==sha([t['x'][:d],t['y'][:d]]) and measured['artifact']==v['sha'])
    require(type(measured['head'])is int and measured['head']==h,'polarity')
    require(measured['features']==np.packbits(raw).tobytes().hex(),'D01 features')
    total=int(np.count_nonzero(paid[:d]!=t['y'][:d]))
    stats['ties']+=int(total==2*d)
    stats['flips']+=h
    correct=raw^h
    strata,hits,q=quality(correct,target)
    require(type(measured['hits'])is int and measured['hits']==hits)
    require(measured['strata']==strata)
    eligible(measured['execution'])
    within=t['ok'] and eligible(v['cost'],measured['fee'])
    require(measured['ok']is within)
    if not within:
        q=0.
    require(measured['q']==q,'Q')
    stats['grades']+=1
    stats['miss']+=int(not within)
    stats['max_cpu']=max(stats['max_cpu'],v['cost']['cpu']+measured['fee']['cpu'])
    stats['max_kib']=max(stats['max_kib'],v['cost']['kib'],measured['fee']['kib'])
    return h,q,hits


def audit(root,stage,b):
    files=[archive(root,z+'-'+b)for z in ('buy',stage,'grade-'+stage)]
    stats=Counter()
    rows=[]
    groups=defaultdict(list)
    seen=set()
    expect=None
    for t,c,g in zip(*files,strict=True):
        s,rev=verify(t,b)
        require(t['sha']==c['sha']==g['sha'])
        eligible(g['cost'])
        tests=goals(t['g'])
        truth=[signal(s,x)[0]^rev for x in tests]
        require(g['goals']==sha([[x.tolist(),v.tolist()]for x,v in zip(tests,truth)]),'goals')
        target=np.ravel(truth)
        require(c['arms'].keys().isdisjoint(g['extras']))
        if stage=='base':
            modes=('old','divider','random','library','consensus','identity','minimum','whole','whole-minimum')
            require(set(c['arms'])=={m+tag for m in modes for tag in ('','-cold')})
            require(c['audit']=='consensus' and set(g['extras'])=={'oracle'})
        items=c['arms']|g['extras']
        if expect is None:
            expect=sorted(items)
        require(sorted(items)==expect==sorted(g['arms']))
        checked={}
        for name,v in items.items():
            digest=v['sha']
            n=32 if name.endswith('-cold')else 16
            if name not in g['extras']:
                require(v['prefix']==sha([t['x'][:n],t['y'][:n]]),'fit')
            if name=='oracle':
                require(v['s']==s)
            if name in ('old','old-cold'):
                require(v['s']==D01)
            if name.startswith('identity'):
                other=c['arms'][name.replace('identity',c['audit'])]
                require(dict(v,cost=other['cost'])==other,'identity')
            if digest not in checked:
                require(v['raw']==lower(v['s']),'canonical lowering')
                vm=Machine(v['raw'])
                if digest not in seen:
                    stats['all_state_inputs']+=vm.proof(v['s'])
                    seen.add(digest)
                paid,raw=vm.release(t['x'],tests,v['s'])
                cap=upper(raw,target)
                checked[digest]=vm.metadata,paid,raw,cap,v['raw'],v['s'],{}
            info,paid,raw,limit,body,spec,alias=checked[digest]
            require(all(v[k]==w for k,w in info.items()) and v['raw']==body and v['s']==spec)
            if name=='oracle':
                require(np.array_equal(raw^rev,target))
            for k in ('nodes','cells','bytes','charge'):
                stats['max_'+k]=max(stats['max_'+k],v[k])
            stats['artifacts']+=1
            measured=g['arms'][name]
            require(set(measured)==({'32'}if n==32 else {'16','32'}))
            if n==16:
                require(measured['16']['features']==measured['32']['features'])
            for tag,detail in measured.items():
                h,q,hits=score(t,v,detail,int(tag),paid,raw,target,stats)
                require(q<=limit,'decoder bound')
                if h not in alias:
                    alias[h]=separate(s,v['s'],h^rev)
                witness=alias[h]
                require(witness or hits==3072,'all-word equivalence')
                stats['same_goals_only']+=int(hits==3072 and bool(witness))
                stats['all_words']+=int(not witness)
                stats['alias']+=int(not witness and (s!=v['s'] or h!=rev))
                if name.startswith('identity'):
                    peer=g['arms'][name.replace('identity',c['audit'])][tag]
                    require(all(detail[k]==peer[k]for k in ('artifact','prefix','head','hits','strata','features')))
                rows.append([t['g'],t['k'],name,tag,digest,sha(detail['features'].encode()),h,hits,q,witness])
                groups[t['k']+' '+name+' '+tag].append([q,limit,*detail['strata'],int(q>=.90),
                    int(s==v['s']and h==rev),int(hits==3072),int(not witness)])
    stats['distinct']=len(seen)
    results={}
    for name,entries in groups.items():
        require(len(entries)==8)
        columns=list(zip(*entries))
        results[name]=[math.fsum(z)/8 for z in columns[:2]]+[sum(z)for z in columns[2:]]
    return dict(stats=stats,digest=sha(rows),arms=expect,summary=results)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    p.add_argument('stage')
    p.add_argument('buyers',nargs='*',default=FIXED)
    a=p.parse_args()
    print(json.dumps({b:audit(a.root,a.stage,b)for b in a.buyers},sort_keys=True,separators=(',',':')))
