"""Replay of fixed-price counterfactual purchases, naming repair and grades."""
from collections import Counter,defaultdict
from functools import lru_cache
from itertools import product
from pathlib import Path
import json
import sys
import numpy as np
import torch
from lab.sparse_writes import build
from prefill.review import proposals_check as host
if __package__:
    from . import options_check as c
    from . import retain_check as fit
else:
    import options_check as c
    import retain_check as fit

SWAPS=tuple('swap'+str(n) for n in range(25,33))
VARIANTS=('zero','replay')+SWAPS
PICKS=('16','24','32')+VARIANTS


def paths(x):
    c.check(len(x)==32 and x[:2]==c.OPEN,'original')
    pool={n:[q for q in x[2:16] if len(q)==n] for n in (4,5,6)}
    replay=x[:16]
    zero=x[:16]
    substitutes=0
    for j in range(16,32):
        old=x[j]
        n=len(old)
        pos=sum(len(q)==n for q in x[16:j])
        if pool[n]:
            replay.append(pool[n][pos%len(pool[n])])
        else:
            replay.append([0]+[7]*(n-3)+x[2][-2:])
            substitutes+=1
        zero.append([0]+[7*(a//7) for a in old[1:-2]]+old[-2:])
    out={'replay':replay,'zero':zero,'16':x[:16],'24':x[:24],'32':x}
    for j,tag in enumerate(SWAPS,24):
        edit=x[j].copy()
        for i in range(1,len(edit)-2):
            edit[i]=edit[i]+7 if edit[i]<147 else edit[i]-140
        out[tag]=x.copy()
        out[tag][j]=edit
        c.check([i for i in range(32) if x[i]!=out[tag][i]]==[j],'one replacement')
    price=c.charges(x,21)
    for tag in VARIANTS:
        words=out[tag]
        c.check(words[:16]==x[:16] and c.charges(words,21)==price and
                list(map(len,words))==list(map(len,x)),'equal prices')
    return out,substitutes


def events(x,y):
    return [c.digest([x[:j],y[:j],q]) for j,q in enumerate(x)]


def lookup(model,words):
    """Each terminal default reads only the recorded writes to its destination."""
    shift,laws,masks=model
    ans=[]
    for w in words:
        if len(w)==1:
            ans.append(w[0])
        elif len(w)==2:
            b,v=divmod(w[1]-7,7)
            ans.append(c.op(b+shift,w[0],v))
        else:
            reader=w[-1]-154
            amounts=[a%7 for a in w[1:-2] if masks[reader]>>(a//7-1)&1]
            arg=0 if not amounts else min(6,sum(amounts)) if laws[reader] else amounts[-1]
            ans.append(c.op(reader+shift,w[-2],arg))
    return ans


@lru_cache(None)
def event_values(ops,r,y):
    """All subsets of the distinct writes, with a single bit for a repeated key."""
    names=list(dict.fromkeys(k for k,_ in ops))
    p=1./7
    density=np.zeros((2,8))
    for selected in product((False,True),repeat=len(names)):
        use=dict(zip(names,selected,strict=True))
        code=0
        active=[]
        for k,v in ops:
            code=(code>>1)+4*use[k]
            if use[k]:
                active.append(v)
        if not active:
            active=[0]
        for tag,arg in enumerate((active[-1],min(6,sum(active)))):
            if c.op(r,c.LINES[r%7],arg)==y:
                density[tag,code]=np.prod([p if item else 1-p for item in selected])
    z=np.zeros((len(names),2,7))
    for j,key in enumerate(names):
        bit=next(i for i,(k,_) in enumerate(ops) if k==key)+3-len(ops)
        hit=(np.arange(8)&(1<<bit))>0
        for law,d in enumerate(density):
            total=d.sum()
            a=d[hit].sum()
            b=d[~hit].sum()
            v=np.log((a/p+1e-10)/(b/(1-p)+1e-10))
            z[j,law]=(np.clip(v,-6,6),1,a>0 and b==0,b>0 and a==0,total==0,
                      max(-12,np.log(total+1e-10)),a/total if total else 0.)
    return names,z


@torch.no_grad()
def decide(weights,x,y):
    plain=[6-a if y[0]==5 else a for a in y]
    shift=[c.op(j,1,5) for j in range(7)].index(plain[1])
    model=[shift,[0]*21,[0]*21]
    if lookup(model,x)==plain:
        info=dict(direct=True)
    else:
        c.check(shift==0,'shift law')
        features=np.zeros((21,21,2,7))
        for q,value in zip(x[2:],plain[2:],strict=True):
            r=q[-1]-154
            names,z=event_values(tuple(divmod(t-7,7) for t in q[1:-2]),r,value)
            features[names,r]+=z
        features/=(6,2,1,1,1,6,1)
        tensor=torch.from_numpy(np.clip(features,-3,3).astype('<f4').reshape(1,21,21,14))
        links,laws=fit.outputs(weights,'live',tensor)
        model=[0,(laws[0]>0).int().tolist(),[sum(1<<j for j,b in enumerate(v) if b>0)
                                             for v in links[0].T.tolist()]]
        info=dict(logits=[c.digest(a.numpy().astype('<f4').tobytes()) for a in (links,laws)])
    vm=build(model)
    raw=vm.dump().encode()
    graph=dict(model=model,sha=c.digest(raw),cells=len(vm.initial),size=len(raw),nodes=len(vm.ops))
    return dict(prefix=c.digest([x,y]),graph=graph,stats=info)


def read(path):
    return json.loads(path.read_bytes())


def weights(root):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    p=torch.load(root/'select-live/500.pt',map_location='cpu',weights_only=True)
    digest=fit.network.fingerprint(p)
    c.same(digest,read(root/'select-live/steps.json')[-1]['key'],'weights')
    for b in host.BUYERS:
        c.same(digest,read(root/'select'/b/'key')['keys']['live'],'deployment')
    return p


def legacy(repaired):
    c.check(set(repaired)==set(PICKS),'13 independent entries')
    return {a.removeprefix('swap'):repaired[a] for a in PICKS if a!='32'}


def load_record(path):
    data,bill=read(path)
    c.check(len(bill['time'])==2 and 0<=min(bill['time']) and max(bill['time'])<float('inf')
            and bill['peak']>0,'timing')
    return data


def verify_choices(root,p):
    rows={}
    stats=Counter()
    arms=Counter()
    totals=Counter()
    expected=Counter()
    tags=[]
    for buyer,g,k in product(host.BUYERS,range(16),host.KINDS):
        file=f'{g}-{k}.json'
        name=buyer+'-'+file
        tape=read(root/'buy'/buyer/file)[0]['tape']
        selected=read(root/'select'/buyer/file)[0]
        tag=c.digest(tape)
        c.same(tag,selected['tape'],'purchase commitment')
        device,flag=host.material(g,k)
        x,y=tape['x'],tape['y']
        c.same(host.execute(device,x,flag),y,'actual replies')
        c.same(events(x,y),tape['events'],'actual log')
        c.same(c.charges(x,21),tape['bill'],'actual price')
        totals.update(tape['bill'])
        words,sub=paths(x)
        results={}
        calls={}
        stats.update(substitutions=sub)
        for a in PICKS:
            v=words[a]
            z=host.execute(device,v,flag)
            calls[a]=z
            pred=decide(p,v,z)
            arms['direct' if pred['stats'].get('direct') else 'live']+=1
            if a in ('16','32'):
                lock=selected['locks'][a]
                c.same(pred,dict(prefix=lock['prefix'],graph=lock['graphs']['live'],
                                 stats=lock['stats']['live']),'original decision')
            if a in VARIANTS:
                price=c.charges(v,21)
                expected.update(price)
                pred.update(y=z,events=c.digest(events(v,z)),bill=price)
            if a in SWAPS:
                at=int(a[4:])-1
                c.check(all(u==v0 for i,(u,v0) in enumerate(zip(z,y)) if i!=at),'other replies')
            if a in ('replay','zero'):
                for j in range(16,32):
                    if a=='replay' and v[j] in x[2:16]:
                        correct=y[x.index(v[j])]
                    else:
                        correct=lookup([device[1],[0]*21,[0]*21],[v[j]])[0]
                        correct=6-correct if flag else correct
                    c.check(z[j]==correct,'neutral response')
            results[a]=pred
        first=load_record(root/'controls'/name)
        recovered=load_record(root/'replacement'/name)
        c.same(first,dict(picks=legacy(results),substitutes=sub,tape=tag),'preserved 12 picks')
        c.same(recovered,dict(picks=results,substitutes=sub,tape=tag,prior=c.digest(first)),
               'restored 13 picks')
        stats.update(histories=1,retained=len(first['picks']),corrected=len(results),
                     input_changed=int(results['32']['prefix']!=first['picks']['32']['prefix']),
                     byte_changed=int(results['32']['graph']['sha']!=first['picks']['32']['graph']['sha']))
        tags.append(c.digest(recovered))
        rows[buyer,g,k]=(words,calls,results,c.digest(first),tags[-1],c.digest(selected['locks']))
    c.check(all(expected[a]==10*n for a,n in totals.items()),'variant aggregate charge')
    return rows,dict(history=c.digest(tags),repair=stats,dispatch=arms,baseline=totals,variants=expected)


def grade(item,words,y,tests,target):
    graph=item['graph']
    scored=lookup(graph['model'],words)
    costs=[sum(abs((6-a if rev else a)-b) for a,b in zip(scored,y,strict=True)) for rev in (False,True)]
    reverse=costs[1]<costs[0]
    output=[6-u if reverse else u for u in lookup(graph['model'],tests)]
    return dict(sha=graph['sha'],flag=reverse,paid=costs,answers=output,
                hits=sum(a==b for a,b in zip(output,target,strict=True)))


def first_error(model,words,y):
    reverse=y[0]==5
    return next((i for i,(a,b) in enumerate(zip(lookup(model,words),y,strict=True),1)
                 if (6-a if reverse else a)!=b),None)


def compare(z,before,after,v1,v2,y1,y2):
    changed=y1!=y2
    c1,c2=before['stats'].get('logits'),after['stats'].get('logits')
    graph_changed=before['graph']['sha']!=after['graph']['sha']
    output_changed=v1['answers']!=v2['answers']
    z.update(records=1,reply=int(changed),graph=int(graph_changed),prediction=int(output_changed),
             changed_ratings=sum(u!=w for u,w in zip(v1['answers'],v2['answers'],strict=True)),
             score=int(v1['hits']!=v2['hits']),improved=int(v2['hits']>v1['hits']),
             lost=int(v2['hits']<v1['hits']),head=int(v2['flag']!=v1['flag']),
             direct_pair=int(c1 is None and c2 is None),dispatch_change=int((c1 is None)!=(c2 is None)),
             same_reply_graph=int(not changed and graph_changed),
             same_reply_prediction=int(not changed and output_changed))
    if c1 is not None and c2 is not None:
        z.update(neural=1,logit=int(c1!=c2),link=int(c1[0]!=c2[0]),mode=int(c1[1]!=c2[1]))


def evaluate(root,rows,receipt):
    scores=defaultdict(Counter)
    by_kind=defaultdict(Counter)
    cohorts=defaultdict(Counter)
    differences=defaultdict(Counter)
    swaps=defaultdict(Counter)
    compared=defaultdict(Counter)
    tags=[]
    partials=set()
    counts=Counter()
    for (buyer,g,k),(words,calls,choices,oldkey,key,initial) in rows.items():
        device,flip=host.material(g,k)
        tests=host.queries(g)
        truth=host.execute(device,tests,flip)
        file=f'{g}-{k}.json'
        name=buyer+'-'+file
        prediction={a:grade(choices[a],words[a],calls[a],tests,truth) for a in PICKS}
        evidence=load_record(root/'followup'/name)
        c.same(evidence,dict(lock=key,truth=c.digest(truth),grades=prediction),'13 consequences')
        tags.append(c.digest(evidence))
        counts.update(arms=len(prediction),answers=len(prediction)*128)
        legacy_path=root/'consequences'/name
        if legacy_path.exists():
            partials.add(name)
            c.same(load_record(legacy_path),dict(lock=oldkey,truth=c.digest(truth),grades=legacy(prediction)),
                   'preserved partial consequences')
        frozen=grade(choices['16'],words['32'],calls['32'],tests,truth)
        early=read(root/'judge16'/buyer/file)[0]
        full=read(root/'judge32'/buyer/file)[0]
        for original in (early,full):
            c.same([original['lock'],original['truth']],[initial,c.digest(truth)],'original lock')
        for expected,previous in ((prediction['16'],early['scores']['live-16']),
                                  (prediction['32'],full['scores']['live-32']),
                                  (frozen,full['scores']['live-16'])):
            c.same({j:previous[j] for j in expected},expected,'old grades')
        at=first_error(choices['16']['graph']['model'],words['32'],calls['32'])
        c.same(at,full['scores']['live-16']['first'],'first error')
        period='none' if at is None else 'early' if at<=16 else '17-24' if at<=24 else '25-32'
        group='structure' if k in ('last','total') else 'controls'
        totals=dict(devices=1,frozen=frozen['hits'])
        totals.update({a:prediction[a]['hits'] for a in ('16','24','32','replay','zero')})
        for dest in (scores[buyer+'.'+group],by_kind[buyer+'.'+k],cohorts[group+'.'+period]):
            dest.update(totals)
        for a in ('24','32','zero','replay'):
            first,last=prediction['16'],prediction[a]
            compared[buyer+'.'+group+'.'+a].update(
                histories=1,signals=int(choices['16']['stats']!=choices[a]['stats']),
                changed_graph=int(first['sha']!=last['sha']),
                changed_predictions=int(first['answers']!=last['answers']),
                gains=int(first['hits']<last['hits']),losses=int(first['hits']>last['hits']))
        for a in VARIANTS:
            common=(choices['32'],choices[a],prediction['32'],prediction[a],calls['32'],calls[a])
            category='swap' if a in SWAPS else a
            compare(differences[buyer+'.'+group+'.'+category],*common)
            if a in SWAPS:
                compare(swaps[group+'.'+a],*common)
    c.check(partials=={f'fixed-0-{k}.json' for k in ('keep','invert','route')},'partial coverage')
    return dict(receipt,followup=c.digest(tags),counts=counts,prior_partial=len(partials),
                scores=by_kind,combined=scores,against_early=compared,cohorts=cohorts,sensitivity=differences,swaps=swaps)


def run(root):
    stamp=read(root/'controls/key')
    c.same(stamp,read(root/'consequences/key'),'old key')
    fresh=read(root/'replacement/key')
    c.same(fresh,read(root/'followup/key'),'new key')
    c.same({**stamp,'prefill/late_recover.py':c.digest((host.ROOT/'prefill/late_recover.py').read_bytes())},
           fresh,'revision')
    for src,sha in fresh.items():
        path=(host.ROOT/src).resolve()
        c.check(path.is_relative_to(host.ROOT),'file scope')
        c.same(c.digest(path.read_bytes()),sha,'source')
    rows,receipt=verify_choices(root,weights(root))
    receipt['source']=c.digest(fresh)
    return evaluate(root,rows,receipt)


if __name__=='__main__':
    print(c.encode(run(Path(sys.argv[1]) if len(sys.argv)>1 else host.ROOT/'prefill/.cache')).decode())
