"""Independent experiment-design reader. Fixture comparison and archived buyer decisions."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import product
from math import lcm
from random import Random
import json
import numpy as np

WORDS=tuple(product(range(4),repeat=6))
GOALS=np.random.default_rng(915863).integers(0,4,(96,9),dtype=np.int16)


def check(ok,why):
    if not ok:
        raise ValueError(why)


def tag(thing):
    b=json.dumps(thing,separators=(',',':'),sort_keys=True,allow_nan=False).encode()
    return sha256(b).hexdigest()


def pack(g,l,h):
    return tuple(tuple(map(int,row)) for row in g),tuple(map(int,l)),tuple(map(int,h))


@lru_cache(32768)
def quotient(model):
    """Mark separated state pairs, then serialize one row per reachable equivalence class."""
    g,l,h=model
    n=len(g)
    # Pair set after each pass represents indistinguishability through that horizon.
    equal={(a,b) for a in range(n) for b in range(a)
           if l[a]==l[b] and h[a]==h[b]}
    passes=0
    while True:
        passes+=1
        remove=set()
        for a,b in equal:
            for u,v in zip(g[a],g[b]):
                if u!=v and (max(u,v),min(u,v)) not in equal:
                    remove.add((a,b))
                    break
        if not remove:
            break
        equal.difference_update(remove)
    rep=[next((b for b in range(a) if (a,b) in equal),a) for a in range(n)]
    names=[0]
    code=[]
    for a in names:
        outs=[]
        for b in g[a]:
            if rep[b] not in names:
                names.append(rep[b])
            outs.append(names.index(rep[b]))
        code.append((l[a],h[a],*outs))
    return tuple(code),4*n*passes


def representatives(models,relabel):
    previous=set()
    indices=[]
    costs=Counter()
    for i,(g,l,h) in enumerate(models):
        q,refine=quotient((g,h if relabel else l,h))
        costs.update(refine=refine,traverse=4*len(q))
        if q not in previous:
            previous.add(q)
            indices.append(i)
    return indices,costs


def outputs(models,indices,work,relabel=False,terminal=False):
    m=len(indices)
    width=max(len(models[j][0]) for j in indices)
    table=np.zeros((m,width,4),dtype=np.int16)
    lamps=np.full((m,width),-1,dtype=np.int16)
    refit=lamps.copy()
    for i,j in enumerate(indices):
        g,l,h=models[j]
        table[i,:len(g)]=g
        lamps[i,:len(g)]=h if relabel else l
        refit[i,:len(g)]=h
    ids=np.arange(m)[:,None]
    current=np.zeros((m,len(GOALS)),dtype=np.int16)
    for a in GOALS.T:
        current=table[ids,current,a]
    y=refit[ids,current]
    work['future']+=m*GOALS.size
    if terminal:
        return y
    # Prefix trie with columns grouped by parent. Seven base-four digits fit int16.
    current=np.zeros((m,1),dtype=np.int16)
    codes=lamps[:,[0]]
    for _ in range(6):
        new=table[ids,current]
        work['advance']+=new.size
        codes=(4*codes[:,:,None]+lamps[np.arange(m)[:,None,None],new]).reshape(m,-1)
        current=new.reshape(m,-1)
    check(0<=codes.min() and codes.max()<16384,'reply code')
    return y,codes.T


def disagreement(codes):
    # Each within-group collision has exactly one later member in a sorted row.
    n=codes.shape[1]
    if n==1:
        return np.zeros(len(codes),dtype=int)
    if n<=8:
        i,j=np.tril_indices(n,-1)
        return 2*np.count_nonzero(codes[:,i]!=codes[:,j],axis=1)
    ordered=np.sort(codes,axis=1)
    resets=np.zeros(codes.shape,dtype=np.int16)
    resets[:,1:]=(ordered[:,1:]!=ordered[:,:-1])*np.arange(1,n)
    ticks=np.arange(n,dtype=np.int16)-np.maximum.accumulate(resets,axis=1)
    return n*(n-1)-2*ticks.sum(1)


def residual(short,y):
    # For each proposed question and realized reply, count terminal label errors
    # relative to an independent, uniform draw from that same reply class.
    w,n=short.shape
    g=y.shape[1]
    if n==1:
        z=np.zeros((w,1),dtype=np.int64)
        return z[:,0].astype(float),z,z+1
    # Equalities over the target labels admit the same inner product as one-hot encoding.
    mismatch=np.zeros((n,n),dtype=np.int64)
    for j in range(n):
        mismatch[j]=np.count_nonzero(y!=y[j],axis=1)
    totals=np.zeros(short.shape,dtype=np.int64)
    sizes=np.zeros_like(totals)
    for j in range(n):
        block=short==short[:,j:j+1]
        sizes[:,j]=block.sum(1)
        totals[:,j]=block@mismatch[j]
    mean=(totals/sizes).sum(1)/(n*g)
    return mean,totals,sizes


def rational_min(totals,sizes):
    denominator=lcm(*map(int,np.unique(sizes)))
    scores=[sum(int(t)*(denominator//int(s)) for t,s in zip(a,b))
            for a,b in zip(totals,sizes)]
    return scores.index(min(scores)),scores


def choose(codes,y,blocked,tape):
    eligible=np.array([i for i,w in enumerate(WORDS) if w not in blocked],dtype=int)
    votes=disagreement(codes)
    candidates=eligible[votes[eligible]>0]
    if not len(candidates):
        j=Random(tape).choice(eligible.tolist())
        return j,dict(gini=0,short=0,minimum=None),Counter(fallback=1)
    candidates=candidates[np.lexsort((candidates,-votes[candidates]))][:64]
    costs,numerators,counts=residual(codes[candidates],y)
    j=int(costs.argmin())
    # Restrict expensive rational verification to very close minima.
    near=np.flatnonzero(costs<=costs[j]+1.e-12)
    extra=Counter(split=1)
    if len(near)>1:
        k,scores=rational_min(numerators[near],counts[near])
        pos=near.tolist().index(j)
        check(scores[pos]==scores[k],'floating-point strict reversal')
        extra.update(tied=sum(s==scores[k] for s in scores)>1,
                     tie_order_shift=bool(near[k]!=j))
    i=int(candidates[j])
    return i,dict(gini=int(votes[i]),short=len(candidates),minimum=float(costs[j])),extra


def inquiry(models,paid,tape,relabel=False):
    reps,cost=representatives(models,relabel)
    selected=(reps if len(reps)<=128 else
              [reps[i] for i in np.linspace(0,len(reps)-1,128,dtype=int)])
    y,codes=outputs(models,selected,cost,relabel)
    blocked={tuple(word) for word,_ in paid}
    j,info,extra=choose(codes,y,blocked,tape)
    return dict(word=list(WORDS[j]),cost=dict(cost),unique=len(reps),retained=len(selected),
                slate=tag(selected),reply=codes[j].tolist(),goals=tag(y.tolist()),**info),extra


def medoid(models,relabel=False):
    reps,cost=representatives(models,relabel)
    y=outputs(models,reps,cost,relabel,True)
    idx=y+4*np.arange(len(GOALS))
    reward=np.bincount(idx.flatten())[idx].sum(1)
    best=reps[int(reward.argmax())]
    return dict(index=best,best=int(reward.max()),cost=dict(cost),unique=len(reps),support=tag(reps))


def sample_bank(models):
    from lab.patch_editor import Programs
    width=max(len(m[0]) for m in models)
    g=np.zeros((len(models),width,4),dtype=np.int16)
    lamps=np.full((len(models),width),-2,dtype=np.int16)
    h=np.zeros_like(lamps)
    count=np.asarray([len(x[0]) for x in models],dtype=np.int16)
    for i,(graph,y,head) in enumerate(models):
        g[i,:count[i]]=graph
        lamps[i,:count[i]]=y
        h[i,:count[i]]=head
    return Programs(g,lamps,count,np.zeros_like(g,dtype=bool)),h


def random_models(n):
    rng=Random(171909+n)
    out=[]
    for _ in range(n):
        m=rng.randrange(3,9)
        g=[[rng.randrange(m) for _ in range(4)] for _ in range(m)]
        out.append(pack(g,[rng.randrange(4) for _ in range(m)],
                        [rng.randrange(4) for _ in range(m)]))
    return out


def fixtures():
    # Production functions are invoked for fixture comparisons only.
    from lab import patch_probe as tool
    check(tuple(tool.pool())==WORDS,'word order')
    totals=Counter()
    for size in (1,2,4,7,13,32,64,127,128,129,143):
        models=random_models(size)
        models.extend(models[:4])
        bank,heads=sample_bank(models)
        for relabel in (False,True):
            paid=[(list(w),[]) for w in WORDS[::173]]
            decision,extra=inquiry(models,paid,901,relabel)
            expected=tool.ask_next(bank,heads,paid,901,relabel)
            check(expected==decision,('inquiry',size,relabel))
            terminal=medoid(models,relabel)
            check((terminal['index'],terminal)==tool.terminal(bank,heads,relabel),'vote')
            reps,c=representatives(models,relabel)
            ids=tool.classes(bank,heads,Counter(),relabel)
            check(reps==ids.tolist(),'support')
            _,codes=outputs(models,reps,c,relabel)
            direct=tool.replies(bank.take(ids),(heads if relabel else bank.lamp)[ids],Counter())
            check(np.array_equal(codes,direct),'all replies')
            check(np.array_equal(disagreement(codes),tool.gains(direct)),'pair counts')
            totals.update(extra)
            totals.update(fixtures=1,all_codes=codes.size,all_gains=len(codes),
                          capped=len(reps)>128)
    return totals


def prefix(base,paid,net):
    from morphism.review import search_review as s
    memory=[]
    prior=[]
    for n in (8,10,12):
        _,r,_=s.request(base,paid[:n],net,memory)
        prior.append([tag(r),r['steps']])
        memory=r['memory']
    return prior,r


def direct(base,paid,entry):
    """Reconstruct the completion candidates from paid replies and selected edits."""
    from morphism.review import completion_review as c
    x,bill,paths,g,heads,lengths=c.slate(base,paid,entry['selected'],entry['memory'])
    models=[]
    for j,z in enumerate(paths):
        graph,labels,_=c.decode(base,z)
        check(tuple(map(tuple,g[j,:lengths[j]]))==graph,'completion decode')
        models.append((graph,labels,tuple(map(int,heads[j,:lengths[j]]))))
    return models,dict(bill,slate=tag(paths)),paths,int(x[:,18].argmax())


@lru_cache(1)
def whole(base_json):
    from morphism.review import reader as r
    return r.script_bank(json.loads(base_json))


def public(base,paid,surviving):
    """Independent enumeration and screening. Use the supplied public protocol filter."""
    from morphism.public_filter import restrict
    from morphism.review import reader as r
    steps=sum(len(w) for w,_ in paid)
    root=base['graph']
    lamps=base['labels']
    head=r.refit(root,paid)
    compatible=r.matches(root,head,paid)
    info=dict(compatible=compatible)
    if compatible:
        models=[pack(root,lamps,head)]
        surviving=None
    else:
        if surviving is None:
            bank=whole(json.dumps(base,sort_keys=True))
            remainder,advances=r.filter_bank(base,bank,paid)
            surviving,charges=restrict(base,remainder)
            info.update(tried=len(bank),filtered=charges)
            steps+=advances+charges.get('pair_edges',0)+charges.get('refinement_edges',0)
        else:
            info.update(tried=len(surviving))
            surviving,advances=r.filter_bank(base,surviving,paid[-1:])
            steps+=advances
        # Lexicographic unsigned table order, independent of script generation order.
        rows=sorted(set(map(bytes,surviving)))
        info.update(survived=len(surviving),distinct=len(rows),
                    slate=sha256(b''.join(rows)).hexdigest())
        models=[]
        for encoded in rows:
            lights=lamps+([encoded[-1]] if encoded[-1]!=4 else [])
            g=[list(encoded[i:i+4]) for i in range(0,4*len(lights),4)]
            models.append(pack(g,lights,r.refit(g,paid)))
    info['steps']=steps+len(models)*len(paid)*max(len(w) for w,_ in paid)
    return models,info,surviving


def export(base,paid,current):
    models,expansion,paths,table=direct(base,paid,current)
    decision=medoid(models,current['compatible'])
    index=decision['index']
    choices=dict(expansion=expansion,choice=decision,table=table,
                 script=paths[index],steps=expansion['steps']+sum(decision['cost'].values()))
    return models[index][0],choices


def forecast(base,paid,current,cache,tape,turn):
    # No labels beyond paid, host, board key or case type enter this function.
    if current is None:
        models,info,cache=public(base,paid,cache)
        relabel=info['compatible']
    else:
        models,info,_,_=direct(base,paid,current)
        relabel=current['compatible']
    exp,extra=inquiry(models,paid,735191*tape+turn,relabel)
    event=dict(prefix=tag(paid),info=info,forecast=exp)
    event['commitment']=tag(event)
    return event,cache,extra


def match(observed,claimed,label):
    if observed==claimed:
        return
    for k in sorted(set(observed)|set(claimed)):
        if observed.get(k)!=claimed.get(k):
            raise ValueError((label,k,str(observed.get(k))[:450],str(claimed.get(k))[:450]))
    raise ValueError(label)


def compact(z):
    out={k:v for k,v in z.items() if k!='levels'}
    out['signature']=tag(z)
    return out


def replay(base,prefix_rows,tape,net,start,observed,bill):
    from morphism.review import search_review as s
    paid=list(prefix_rows)
    check(len(paid)==12,'prefix length')
    stamp,current=start
    check(stamp==observed['prefix'],'incoming prefix')
    check(len(observed['rows'])==len(observed['events'])==4,'four events')
    work=sum(n for _,n in stamp)
    cache=None
    metrics=Counter(sessions=1)
    mass=[]
    for i in range(4):
        event,cache,ties=forecast(base,paid,current,cache,tape,i)
        metrics.update(ties)
        claim=observed['events'][i]
        match(event,{k:v for k,v in claim.items() if k not in ('match','updated')},
              ('before reply',i))
        d=event['forecast']
        work+=event['info']['steps']+sum(d['cost'].values())
        w=d['word']
        check(w not in [u for u,_ in paid],'repeated question')
        # Open exactly one transcript response, after forecasting and checking its commitment.
        question,reply=observed['rows'][i]
        check(w==question and len(reply)==7,'response order')
        label=int(''.join(map(str,reply)),4)
        count=d['reply'].count(label)
        check(count==claim['match'],'realized support')
        metrics.update(probes=1,off_support=count==0,singleton=d['retained']==1,
                       classes=d['unique'],subsampled=d['unique']>128,retained=d['retained'],
                       support_hits=count,forecast_advances=sum(d['cost'].values()))
        mass.append((count,d['retained']))
        paid.append([w,reply])
        if net is not None:
            _,current,_=s.request(base,paid,net,current['memory'])
            work+=current['steps']
            match(compact(current),claim['updated'],('search',i))
            metrics.update(updates=1,candidates=current['tested'],slates=len(current['levels']))
        else:
            check('updated' not in claim,'public update')
    check(work==observed['steps'],'work')
    metrics.update(steps=work,over_limit=work>10_000_000,
                   any_off_support=any(not a for a,b in mass))
    if current is not None:
        graph,choice=export(base,paid,current)
        match(choice,bill['choice'],'vote')
        check(stamp==bill['work']['start'],'restart prefix')
        check(bill['work']['suffix']==[a['updated']['signature'] for a in observed['events']],
              'restart suffix')
        metrics.update(terminal=1)
    else:
        graph=None
    return paid,metrics,mass,graph


def inspect(row,unit,start,net):
    from morphism.review import reader as r
    buyer=unit['buyer']
    check(all(row[k]==unit[k] for k in ('group','case','kind')),'row identity')
    base=row['base']
    proof=unit['purchase']
    if buyer=='original':
        check(proof is None and unit['paid']==tag(row['paid']),'original tape')
        check(unit['graphs']['seed_stride2']==row['graphs']['live'],'original seed')
        return Counter(original=1),[]
    arm='live' if buyer=='active' else 'zero_sequential' if buyer=='zero' else None
    paid,metrics,mass,graph=replay(base,row['paid'][:12],row['tape'],net,start,proof,
                                   unit['bills'].get(arm))
    if graph is not None:
        check(unit['graphs'][arm]==list(map(list,graph)),'voted graph')
    if buyer=='active':
        check(unit['audit']['signature']==tag(proof),'reset buyer')
    check(unit['paid']==tag(paid+row['paid'][16:]),'passive continuation')
    # Post-selection checks only. Never supply target labels to the selection routines.
    actual,target=r.world(row['key'],row['kind'])
    check(actual==base and r.matches(target['graph'],target['labels'],paid+row['paid'][16:]),
          'independent response')
    return metrics,mass


BUYERS=('original','active','zero','public')


def inputs(row,buyer,nets):
    net=nets.get({'active':'delayed','zero':'zero'}.get(buyer))
    if net is not None:
        start=prefix(row['base'],row['paid'][:12],net)
    else:
        start=([],None)
    return start,net


def unsupported(row,unit,start):
    """Post-selection check of replies absent from the retained forecast."""
    from morphism.review import reader as r
    proof=unit['purchase']
    counts=Counter()
    if proof is None:
        return counts
    base=row['base']
    paid=row['paid'][:12]
    for i,(event,(w,y)) in enumerate(zip(proof['events'],proof['rows'],strict=True)):
        if event['match']==0:
            if unit['buyer']=='public':
                models,info,_=public(base,paid,None)
                compatible=info['compatible']
            else:
                z=start[1] if not i else proof['events'][i-1]['updated']
                models,_,_,_=direct(base,paid,z)
                compatible=z['compatible']
            idx,_=representatives(models,compatible)
            check(len(idx)==event['forecast']['unique'],'full support')
            def predicts(j,fitted):
                g,l,h=models[j]
                return r.observe(g,h if fitted else l,w)==y
            if compatible:
                counts['miss_compatible']+=1
            elif any(predicts(j,False) for j in idx):
                check(len(idx)>128,'unexplained support omission')
                counts['miss_subsample']+=1
            else:
                counts['miss_full']+=1
            if any(predicts(j,True) for j in idx):
                counts['miss_with_fitted_match']+=1
            counts['miss_fallback']+=int(not event['forecast']['short'])
        paid=paid+[[w,y]]
    return counts



def verify(row,unit,start,net):
    count,mass=inspect(row,unit,start,net)
    count.update(unsupported(row,unit,start))
    if unit['buyer']=='active':
        stamps=[[tag({k:v for k,v in q.items() if k not in ('forecasts','graph')}),q['steps']]
                for q in row['path'][:3]]
        check(stamps==start[0],'original prefix')
    count.update(prefix_requests=len(start[0]))
    detail=dict(key=[unit[k] for k in ('group','case','kind','buyer')],count=dict(count),mass=mass,
                sha=tag(unit))
    if unit['purchase'] is not None:
        detail['questions']=[v[0] for v in unit['purchase']['rows']]
    return detail


def collect(records):
    from fractions import Fraction
    cumulative=Counter()
    methods={}
    groups={}
    histograms={}
    probabilities={}
    combinations={}
    order=[]
    for record in records:
        h,i,k,buyer=record['key']
        order.append([h,i,k,buyer])
        cumulative.update(record['count'])
        m=methods.setdefault(buyer,{}).setdefault(k,Counter())
        m.update(record['count'])
        group=groups.setdefault(str(h),{}).setdefault(buyer,Counter())
        group.update(record['count'])
        if buyer=='original':
            continue
        hist=histograms.setdefault((buyer,k),Counter())
        for count,n in record['mass']:
            hist[Fraction(count,n)]+=1
        combinations.setdefault((h,i,k),{})[buyer]=record['questions']
    check(len(order)==2048 and len(set(map(tuple,order)))==2048,'coverage')
    check(cumulative['probes']==6144 and cumulative['updates']==4096,'request coverage')
    check(cumulative["off_support"]==sum(cumulative[k] for k in ("miss_full","miss_compatible","miss_subsample")),"miss classification")
    for (buyer,k),hist in histograms.items():
        avg=sum(mass*n for mass,n in hist.items())/sum(hist.values())
        probabilities.setdefault(buyer,{})[k]=dict(mean=float(avg),zero=hist[0],one=hist[1])
    same={}
    for (_,_,k),d in combinations.items():
        counts=same.setdefault(k,Counter())
        for a,b in (('active','zero'),('active','public'),('zero','public')):
            pair=a+'_'+b
            counts[pair+'_first']+=int(d[a][0]==d[b][0])
            counts[pair+'_all']+=int(d[a]==d[b])
    return dict(checks=cumulative,methods=methods,groups=groups,
                realized_probability=probabilities,same_questions=same)


def check_units():
    from morphism.review import completion_review as c,reader as r,search_review as s
    teacher={(v['group'],v['mode'],v['end']):v['model'] for v in c.read('teaching')[0]}
    for h in range(8):
        sources={b:c.read(f'probe-{h}-{b}')[0] for b in BUYERS}
        panel=c.read(f'panel-{h}')[0]
        check(len(panel)==64 and all(len(batch)==64 for batch in sources.values()),'group')
        nets=s.weights(h,teacher)
        for j,row in enumerate(panel):
            i,k=j//4,r.KINDS[j%4]
            check((h,i,k)==tuple(row[q] for q in ('group','case','kind')),'case')
            for buyer in BUYERS:
                unit=sources[buyer][j]
                check([h,i,k,buyer]==[unit[q] for q in ('group','case','kind','buyer')],'key')
                start,net=inputs(row,buyer,nets)
                record=verify(row,unit,start,net)
                check(record['key']==[h,i,k,buyer] and tag(unit)==record['sha'],'observations')
                yield record


def run():
    return dict(differential=fixtures(),replay=collect(check_units()))


if __name__=='__main__':
    print(json.dumps(run(),sort_keys=True,separators=(',',':')))
