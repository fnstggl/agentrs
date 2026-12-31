"""Independent grading of canonical public deployment records."""
from collections import Counter,defaultdict
from pathlib import Path
import argparse
import json
import numpy as np
if __package__:
    from .read_world import FULL,ONES,archive,digest,eligible,goals,head,require,trace,world
    from .read_machine import machine,outputs
    from .read_tape import FIXED,verify
    from .read_row import normal
else:
    from read_world import FULL,ONES,archive,digest,eligible,goals,head,require,trace,world
    from read_machine import machine,outputs
    from read_tape import FIXED,verify
    from read_row import normal


METHODS=('old','library','random','minimum','identity','sweep')


def verdict(t,v,n,z,field,gold,result):
    flag,errors=head(z,t['y'][:n])
    forecasts=field^(flag*FULL)
    diff=(forecasts^gold).reshape(2,128)
    e=ONES[diff].sum(1)
    strata=(1536-e).tolist()
    exact=(diff==0).sum(1).tolist()
    eligible(result['execution'])
    keep=t['ok'] and eligible(v['cost'],result['fee'])
    awarded=sum(strata) if keep else 0
    computed=dict(artifact=v['sha'],prefix=digest([t['x'][:n],t['y'][:n]]),
                  fee=result['fee'],execution=result['execution'],head=flag,hits=errors[::-1],
                  ok=keep,prediction=forecasts.astype('<u2').tobytes().hex(),
                  feature=digest(field.astype('<u2').tobytes()),strata=strata,exact=exact,
                  q=awarded/3072)
    require(result==computed,'calibration, predictions or grade')
    return awarded,flag,errors


def binding(s,truth):
    if s[0]!=truth[0]:
        return False
    return all(normal(s[0],a)==normal(s[0],b) for a,b in zip(s[1],truth[1],strict=True))


def baseline(t,archive_record,end,results):
    methods={name:archive_record[name+end] for name in METHODS}
    n=32 if end else 16
    goal=np.asarray(t['y'][:n])^t['y'][0]
    x=t['x'][:n]
    base=int(ONES[goal^x].sum())
    require(methods['old']['s']==[0,[]])
    def err(s):
        return int(ONES[goal^trace(s,x,2)[:,-1]].sum())
    for method,u in methods.items():
        receipt=u['work']
        require(receipt['offset']==t['y'][0] and receipt['base']==base)
        if not base:
            require(u['s']==[0,[]])
        elif method in ('library','random'):
            require(receipt['proposals']==3*(4096 if method=='library' else 32768))
            require(err(u['s'])==min(receipt['best'],base))
            require((u['s'][0]==0)==(base<=receipt['best']))
    w=methods['sweep']['work']
    require(w==methods['minimum']['work']==methods['identity']['work'])
    require(methods['identity']['raw']==methods['sweep']['raw'])
    require(w['minimum']==methods['minimum']['s'])
    if not base:
        results['bypass']+=1
        results['changed_bypass']+=int(t['k'] not in ('Keep','Code'))
        return
    pools=w['work']
    require(len(pools)==3)
    for mode,z in enumerate(pools,1):
        expected=1 if mode==1 else 28
        require((z['seed'],z['passes'],z['starts'],z['evaluations'])==
                (435107+mode,expected,48,expected*48*12*(495 if mode==3 else 165)))
        require(len(z['steps'])==len(z['losses'])==48)
        require(all(type(i) is int and 0<=i<=expected*12 for i in z['steps']))
        require(all(type(i) is int and 0<=i<=12*n for i in z['losses']))
    losses=sum((p['losses'] for p in pools),[])
    best=min(losses)
    first=losses.index(best)
    require(err(w['minimum'])==min(best,base))
    require(w['minimum'][0]==(0 if base<=best else first//48+1))
    require(methods['sweep']['s'][0]==w['index']//48+1)
    require(err(methods['sweep']['s'])==best==losses[w['index']])
    results['pool_worse_than_hold']+=int(best>base)
    results['pool_tied_hold']+=int(best==base)
    results['pooled_edits']+=sum(p['evaluations'] for p in pools)


def audit(root,stage,b):
    charges=Counter()
    stats=defaultdict(Counter)
    seals=[]
    collection=[archive(root,name+'-'+b) for name in ('buy',stage,'grade-'+stage)]
    for t,release,grades in zip(*collection,strict=True):
        truth,flip=verify(t,b)
        g,k=t['g'],t['k']
        require(release['sha']==t['sha']==grades['sha'])
        eligible(grades['cost'])
        arms=release['arms']
        if stage=="challenge":
            require(set(arms)=={"compatible","compatible-cold"} and release["audit"] is None)
        extra=grades['extras']
        require(set(extra)==({'oracle'} if stage=='base' else set()))
        if stage=='base':
            require(extra['oracle']['s']==truth)
            require(set(arms)=={name+s for name in METHODS for s in ('','-cold')})
            for s in ('','-cold'):
                baseline(t,arms,s,charges)
        jobs=goals(g)
        field=[(a.tolist(),(trace(truth,a,n)[:,-1]^(FULL*flip)).tolist()) for n,a in jobs]
        require(digest(field)==grades['goals'])
        target=np.hstack([a for _,a in field])
        cache={}
        require(set(grades['arms'])==set(arms)|set(extra))
        for name,v in (arms|extra).items():
            graph=machine(v)
            if v['sha'] not in cache:
                cache[v['sha']]=outputs(graph,v['s'],t['x'],jobs)
            paid,q=cache[v['sha']]
            model=v['s']
            require(paid[:2].tolist()==[0,FULL])
            freeze=32 if name.endswith('-cold') else 16
            if name not in extra:
                require(v['prefix']==digest([t['x'][:freeze],t['y'][:freeze]]))
            slots=grades['arms'][name]
            require(set(slots)==({'32'} if freeze==32 else {'16','32'}))
            if freeze==16:
                require(slots['16']['feature']==slots['32']['feature'])
                charges['refit_changes']+=slots['16']['head']!=slots['32']['head']
            charges['max_charge']=max(charges['max_charge'],v['charge'])
            charges['max_cells']=max(charges['max_cells'],v['cells'])
            charges['max_nodes']=max(charges['max_nodes'],v['nodes'])
            charges['max_bytes']=max(charges['max_bytes'],v['bytes'])
            charges['artifacts']+=1
            for cap,result in slots.items():
                total,h,err=verdict(t,v,int(cap),paid,q,target,result)
                charges['grades']+=1
                charges['wrong_head']+=int(h!=flip)
                charges['head_ties']+=int(err[0]==err[1])
                charges['misses']+=int(not result['ok'])
                charges['max_fit_cpu']=max(charges['max_fit_cpu'],v['cost']['cpu']+result['fee']['cpu'])
                charges['max_kib']=max(charges['max_kib'],v['cost']['kib'],result['fee']['kib'])
                if name=='oracle':
                    require(total==3072 and h==flip)
                if name.startswith('identity'):
                    baseline_name=name.replace('identity',release['audit'])
                    peer=grades['arms'][baseline_name][cap]
                    require(all(result[j]==peer[j] for j in
                            ('prediction','head','hits','feature','artifact','strata','exact')))
                if k in ('Keep','Code'):
                    charges['control_errors']+=int(total<3072)
                else:
                    group=stats[f'{k} {name} {cap}']
                    group['bits']+=total
                    group['boards']+=sum(result['exact']) if result['ok'] else 0
                    group['perfect']+=int(total==3072)
                    group['wiring']+=int(binding(model,truth))
                    group['mode']+=int(model[0]==truth[0])
                    group['head']+=int(h==flip)
                    group['paid_fit']+=int(min(err)==0)
                seals.append([g,k,name,cap,v['sha'],h,total,result['feature']])
        charges['distinct_per_tape']+=len(cache)
    return dict(measures=charges,aggregate=stats,seal=digest(seals))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('stage')
    p.add_argument('buyers',nargs='*',default=[*FIXED,'active'])
    a=p.parse_args()
    print(json.dumps({b:audit(a.root,a.stage,b) for b in a.buyers},sort_keys=True,separators=(',',':')))
