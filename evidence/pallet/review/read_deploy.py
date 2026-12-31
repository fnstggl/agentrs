"""Independent deployed grade and conventional nomination integrity."""
from collections import Counter,defaultdict
from pathlib import Path
import argparse
import json
import numpy as np
if __package__:
    from .read_world import (archive,batch,eligible,goals,head,machine,profiles,
                             reference,require,sha,simulate,world)
    from .read_tape import FIXED,verify
else:
    from read_world import (archive,batch,eligible,goals,head,machine,profiles,
                            reference,require,sha,simulate,world)
    from read_tape import FIXED,verify

METHODS=('old','minimum','consensus','identity','random','library')
PAIRS=np.array([[10*i+d,j] for i in range(12) for d in (4,5) for j in range(120)])


def signature(spec):
    return simulate(spec,PAIRS)[0].astype('u1').tobytes()


def conditional(spec,x,y):
    table=profiles(spec)
    error=0
    for commands,labels in zip(x,y):
        contacts=[None]*7
        for token,measured in zip(commands,labels):
            row=table[token//10]
            top=max(row[3:6])
            now=top
            for j in range(3):
                c=token%10//2+(2-j if token%2 else j)
                old=contacts[c]
                if old is not None:
                    previous,previous_key=old
                    charge=int(previous_key*row[6]==2)
                    now=max(now,top+previous+charge-row[j])
                contacts[c]=(int(measured)+row[j+3]-top,row[7])
            gap=abs(int(measured)-now)
            error+=gap+(gap>0)
    return error


def base(t,b,n,stats):
    tag='' if n==16 else '-cold'
    models={name:b['arms'][name+tag] for name in METHODS}
    off=t['y'][0][0]-4
    x=t['x'][:n]
    y=np.asarray(t['y'][:n])-off
    def metrics(spec):
        gap=np.abs(simulate(spec,x)[0]-y)
        return int((gap==0).sum()),int(gap.sum())
    unchanged=metrics([0,[]])[0]
    bypass=unchanged==6*n
    require(models['old']['s']==[0,[]])
    for method,a in models.items():
        w=a['work']
        require((w['offset'],w['base'],w['direct'])==(off,unchanged,bypass))
        if bypass:
            require(a['s']==[0,[]])
        elif method in ('random','library'):
            width=24576 if method=='random' else 4096
            require(w['n']==3*width and 0<=w['index']<3*width)
            require(metrics(a['s'])[0]==max(w['hits'],unchanged))
            require(a['s'][0]==(0 if unchanged>=w['hits'] else 1+w['index']//width))
    stats['literal']+=int(bypass)
    stats['changed_literal']+=int(bypass and t['k'] not in ('Keep','Code'))
    q=models['consensus']['work']
    require(q==models['identity']['work']==models['minimum']['work'])
    require(models['identity']['raw']==models['consensus']['raw'])
    require(q['minimum']==models['minimum']['s'])
    if bypass:
        return
    modes=[]
    loss=[]
    require(len(q['runs'])==3)
    for m,w in enumerate(q['runs'],1):
        require((w['seed'],w['reps'],w['steps'])==(695155+m,32,16))
        require(w['tried']==1+11*{1:3,2:513,3:2052}[m])
        require(len(w['loss']) in (0,32) and len(w['counts'])==12)
        if w['loss']:
            require(w['tried']==w['pruned']+sum(w['counts']) and min(w['counts'])>0)
        else:
            require(not any(w['counts']))
        modes.extend([m]*len(w['loss']))
        loss.extend(w['loss'])
        stats['stored_trials']+=len(w['loss'])
        stats['proposed_swaps']+=w['edits']
    hits,gap=q['hits'],q['gap']
    require(len(modes)==len(gap)==len(hits) and len(hits)>0)
    require(all((l==0)==(p==0)==(h==6*n) for l,p,h in zip(loss,gap,hits)))
    first=min(range(len(gap)),key=lambda i:(-hits[i],gap[i]))
    require(q['first']==first)
    require(q['equal']==len(q['agreement'])<=hits.count(max(hits)))
    require(all(1120<=v<=1120*q['equal'] for v in q['agreement']))
    for name,j in (('minimum',first),('consensus',q['index'])):
        s=models[name]['s']
        require(0<=j<len(modes) and s[0]==modes[j] and hits[j]==max(hits))
        require(metrics(s)==(hits[j],gap[j]),'forward loss')
        require(conditional(s,x,y)==loss[j],'conditioned loss')
    if q['equal']==1:
        require(q['minimum'][1]==models['consensus']['s'][1])
        words=np.random.default_rng(695160).integers(120,size=(80,14))
        synth=simulate(q['minimum'],words)[0].astype('u1')
        require(sha(synth.tobytes())==q['synthetic'])
        stats['unique_terminal']+=1
    stats['outperformed_by_literal']+=int(max(hits)<unchanged)


def score(t,candidate,n,paid,raw,target,z):
    h,tally=head(paid,t['y'][:n])
    pred=raw+h
    diff=np.split(pred==target,[64*12])
    hits=[int(z.sum()) for z in diff]
    exact=[int(z.reshape(64,-1).all(1).sum()) for z in diff]
    keep=t['ok'] and eligible(candidate['cost'],z['fee'])
    eligible(z['execution'])
    observed=sum(hits) if keep else 0
    expected=dict(artifact=candidate['sha'],prefix=sha([t['x'][:n],t['y'][:n]]),
                  fee=z['fee'],execution=z['execution'],head=h,hits=tally,ok=keep,
                  feature=sha(raw.astype('<i2').tobytes()),prediction=pred.astype('<i2').tobytes().hex(),
                  strata=hits,exact=exact,q=observed/1792)
    require(z==expected,'grade')
    return observed


def audit(root,stage,buyer):
    recordings=[archive(root,v+'-'+buyer) for v in ('buy',stage,'grade-'+stage)]
    stats=Counter()
    totals=defaultdict(Counter)
    receipts=[]
    for t,b,r in zip(*recordings,strict=True):
        spec,h=verify(t,buyer)
        require(t['sha']==b['sha']==r['sha'])
        g,k=t['g'],t['k']
        field=goals(g)
        gold=[simulate(spec,words)[0]+h for words in field]
        require(sha([[q.tolist(),y.tolist()] for q,y in zip(field,gold)])==r['goals'])
        truth=np.concatenate([z.ravel() for z in gold])
        eligible(r['cost'])
        target=signature(spec)
        extra=r['extras']
        require(set(extra)==({'oracle'} if stage=='base' else set()))
        if stage=='base':
            require(b['audit']=='consensus' and extra['oracle']['s']==reference(spec))
            require(set(b['arms'])=={name+tag for name in METHODS for tag in ('','-cold')})
            for n in (16,32):
                base(t,b,n,stats)
        releases=extra|b['arms']
        require(set(releases)==set(r['arms']) and len(releases)==len(extra)+len(b['arms']))
        cache={}
        for name,v in releases.items():
            made_at=32 if name.endswith('-cold') else 16
            if name not in extra:
                require(sha([t['x'][:made_at],t['y'][:made_at]])==v['prefix'])
            slots=r['arms'][name]
            require(set(slots)==({'16','32'} if made_at==16 else {'32'}))
            vm=machine(v)
            if v['sha'] not in cache:
                paid,raw=batch(vm,v['s'],t['x'],field)
                cache[v['sha']]=(paid,raw,signature(v['s'])==target)
            paid,raw,equivalent=cache[v['sha']]
            stats['artifacts']+=1
            for attr in ('charge','bytes','cells','nodes'):
                stats['max_'+attr]=max(stats['max_'+attr],v[attr])
            if made_at==16:
                require(slots['16']['feature']==slots['32']['feature'])
                stats['refits']+=int(slots['16']['head']!=slots['32']['head'])
            for size,z in slots.items():
                n=int(size)
                points=score(t,v,n,paid,raw,truth,z)
                if name.startswith('identity'):
                    peer=r['arms'][name.replace('identity',b['audit'])][size]
                    require(all(z[u]==peer[u] for u in ('artifact','feature','prediction','head','hits','exact','strata')))
                if name=='oracle':
                    require(h==z['head'] and equivalent and points==1792)
                if equivalent:
                    require(z['head']==h and (not z['ok'] or points==1792))
                stats['peak_cpu']=max(stats['peak_cpu'],v['cost']['cpu']+z['fee']['cpu'])
                stats['peak_kib']=max(stats['peak_kib'],v['cost']['kib'],z['fee']['kib'])
                stats['grades']+=1
                stats['misses']+=int(not z['ok'])
                stats['wrong_shift']+=int(z['head']!=h)
                stats['ties']+=int(z['hits'].count(max(z['hits']))>1)
                if k in ('Keep','Code'):
                    stats['control_errors']+=int(points<1792)
                else:
                    totals[f'{k} {name} {n}'].update(hits=points,jobs=sum(z['exact']) if z['ok'] else 0,
                        paid=int(max(z['hits'])==n*6),shift=int(z['head']==h),perfect=int(points==1792),
                        equivalent=int(equivalent),profiles=int(v['s']==spec))
                receipts.append([g,k,name,n,v['sha'],z['feature'],z['head'],points,equivalent])
        stats['distinct_in_tape']+=len(cache)
    return dict(stats=stats,totals=totals,digest=sha(receipts))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('stage')
    p.add_argument('buyers',nargs='*',default=FIXED)
    a=p.parse_args()
    print(json.dumps({b:audit(a.root,a.stage,b) for b in a.buyers},sort_keys=True,separators=(',',':')))
