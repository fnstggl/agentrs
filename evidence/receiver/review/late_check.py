"""Replay Seek trial substitutions, conditional candidate sets and late decisions."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import json
import sys
import numpy as np

from receiver.review import buy_check as signed
from receiver.review import grade_check as grade
from receiver.review import preflight_check as VM
from receiver.review import selection_check as forms
from receiver.review.practice_check import digest,wire,require as check,load

N=2048
MODES=('top','plain','random')
ENDPOINTS=('frozen','cold','old','none','rescue-top','rescue-plain','rescue-random','reopen')


def stream(seed):
    # Reference MT19937-64 words for the public fixed random streams.
    cap=(1<<64)-1
    v=[seed]
    for j in range(1,312):
        v.append((6364136223846793005*(v[-1]^(v[-1]>>62))+j)&cap)
    j=0
    while True:
        chunk=(v[j]>>31<<31)|(v[j+1]&0x7fffffff)
        x=v[j+156]^(chunk>>1)^((chunk&1)*0xb5026f5aa96619e9)
        v.append(x)
        x^=(x>>29)&0x5555555555555555
        x^=(x<<17)&0x71d67fffeda60000
        x^=(x<<37)&0xfff7eee000000000
        yield x^(x>>43)
        j+=1


def sample(q,bits):
    blocks,stats=forms.membership(list(q),bits)
    count=stats['count']
    check(count>0,'compatible structure')
    rng=stream(19096350)
    indices=[]
    low=(1<<64)%count
    while len(indices)<N:
        z=next(rng)
        stats['rng_calls']+=1
        if z>=low:
            indices.append(z%count)
    # Unrank every public draw within disjoint membership rectangles.
    result=np.zeros((N,3),np.int32)
    h=np.array(indices)
    offset=0
    for mode,approval,eligibility in blocks:
        end=offset+len(approval)*len(eligibility)
        mask=(offset<=h)&(h<end)
        i,j=np.divmod(h[mask]-offset,len(eligibility))
        result[mask,0]=mode
        result[mask,1]=approval[i]
        result[mask,2]=eligibility[j]
        offset=end
    check(offset==count,'support coverage')
    stats.update(draws=N,paid_check_steps=N*len(q),fork_evaluations=512*N,
                 context_bits=256*8*N,random_contexts=256)
    return result,stats


def distances(samples):
    # Count equal descriptions with their full multiplicities.
    keys,back,n=np.unique(samples,axis=0,return_inverse=True,return_counts=True)
    modes,a,d=keys.T
    first,renew=forms.TRUTH[:,a].T,forms.TRUTH[:,d].T
    enter=~first&renew
    waiting=renew|(modes[:,None]==0)
    later=first&waiting
    rng=stream(18896350)
    x=np.arange(256)
    z=x//32*32+[next(rng)%32 for _ in x]
    def fork(loc):
        reverse=loc%8*32+(loc&24)+loc//32
        return (first&~first[:,reverse])|(enter&later[:,loc])
    def sumdist(t):
        positive=n@t
        return np.where(t,len(samples)-positive,positive).sum(1)
    columns=[sumdist(c) for c in (first,renew,enter,later,~first&waiting)]
    mix=int(n@modes)
    columns.append(np.where(modes,len(samples)-mix,mix)*256)
    columns.extend(sumdist(fork(loc)) for loc in (x^31,z))
    return np.column_stack(columns)[back.reshape(-1)]


def labels(m):
    rule,a,d=map(int,m)
    return [('latch','recheck')[rule],forms.RULES[a],forms.RULES[d]]


def rank(samples,scores):
    order=sorted(range(len(samples)),key=lambda j:(scores[j],j))
    unique={}
    for j in order:
        unique.setdefault(tuple(samples[j]),j)
    ascending=list(unique.values())
    approvals={}
    for j in ascending:
        approvals.setdefault(samples[j,1],j)
    selected=list(approvals.values())[:8]
    selected.extend([j for j in ascending if j not in selected][:8-len(selected)])
    random=list(dict.fromkeys(map(tuple,samples)))[:8]
    check(len(selected)==min(len(unique),8) and ascending[0]==selected[0],'priority')
    return [labels(samples[j]) for j in selected],[labels(samples[j]) for j in ascending[:8]], \
           [labels(t) for t in random]


def fp(a):
    return digest(np.asarray(a,dtype='<i4').tobytes())


@lru_cache(None)
def offer(q,bits,w):
    picks,count=sample(q,bits)
    distance=distances(picks)
    risk=sum(v.astype(float)*weight for v,weight in zip(distance.T,w,strict=True))/(256*(N-1))
    top,plain,random=rank(picks,risk)
    return dict(top=top,plain=plain,random=random,counter=count,models=fp(picks),distances=fp(distance))


def proposals(x,y,w):
    q=tuple(grade.action(word) for word in x[2:])
    bits=tuple(int(z==y[0]) for z in y[2:])
    info=dict(prefix=digest([x,y]),normalized=digest(list(zip(q,bits,strict=True))))
    if y[0]!=y[1] or not any(bits):
        model=grade.ROUTE if y[0]!=y[1] else VM.LINEAR
        return dict(info,**{name:[model] for name in MODES})
    return dict(info,**offer(q,bits,w))


def original_pool(bundle,n,rec):
    entries=bundle['choices']
    label='live-'+str(n)
    live=entries[label]
    check(rec['prefix']==live['prefix'] and rec['top']==[v for _,v in live['pool']],'live lock')
    if 'counter' in rec:
        check(rec['plain']==[labels(t) for t in live['plain_codes']],'plain lock')
        check(rec['random']==[labels(t) for t in entries['random-'+str(n)]['plain_codes']],'random lock')
        stage=bundle['draws'][str(n)]['2048']
        check(stage==dict(seed=19096350,bill=rec['counter'],models=rec['models'],
                          distances=rec['distances']),'draw identity')


def substitute(x,y,positions):
    owner={}
    for i in range(2,16):
        owner.setdefault(len(x[i]),i)
    ids=[owner[len(word)] if j in positions else j for j,word in enumerate(x)]
    u,v=[x[i] for i in ids],[y[i] for i in ids]
    check(VM.charges(x)==VM.charges(u),'substitution charges')
    return u,v


def first(m,x,y):
    expected=signed.replies(m,x)
    return next((i for i,(bit,r) in enumerate(zip(expected,y,strict=True),1)
                 if bit!=(r^(1-y[0]))),0)


def select(pool,x,y):
    errors=[first(m,x,y) for m in pool]
    check(all(i>16 or not i for i in errors),'early inconsistency')
    return dict(errors=errors,take=next((i for i,r in enumerate(errors) if r==0),None))


def survivor(pool,state,fallback):
    take=state['take']
    return pool[take] if take is not None else fallback


class Bench:
    def __init__(self,g,kind,x,y):
        self.x=x
        self.q=VM.fresh(g)
        self.ref,self.sign=signed.initial(g,kind)
        check(signed.replies(self.ref,x)==[j^self.sign for j in y],'paid replay')
        self.cache={}
        _,raw,_=self.output(self.ref)
        self.truth=[z^self.sign for z in raw]

    def output(self,m):
        k=wire(m)
        if k not in self.cache:
            compiled=VM.machine(k)[2]
            b=grade.read(m,self.x+self.q)
            check(b[:32]==signed.replies(m,self.x),'paid graph behavior')
            if m[0] in ('latch','recheck'):
                expected=[signed.replay(w,m[1],m[2],m[0]=='recheck')[1] for w in self.q]
                check(b[32:]==expected,'terminal graph behavior')
            self.cache[k]=(dict(zip(map(tuple,self.x),b[:32],strict=True)),b[32:],compiled)
        return self.cache[k]

    def score(self,m,x,y):
        paid,raw,artifact=self.output(m)
        err=sum(paid[tuple(w)]!=v for w,v in zip(x,y,strict=True))
        sign=int(2*err>len(y))
        pred=[v^sign for v in raw]
        match=[v==z for v,z in zip(pred,self.truth,strict=True)]
        return dict(model=m,answers=pred,paid=[err,len(y)-err],sign=sign,hits=sum(match),
                    parts=[sum(match[i:i+64]) for i in range(0,len(match),64)],focus=0,
                    size=artifact['size'],sha=artifact['sha'])


def agree(score,prior):
    for k in ('sha','sign','paid','hits','parts','answers'):
        check(score[k]==prior[k],'cross-deployment '+k)


def sources(root):
    buy=load(root/'buy/seek/key')
    pool=load(root/'pool/seek/key')
    late=load(root/'late/key')
    extra=load(root/'random-again/key')
    check(buy==pool['purchases'] and late['input']==pool and extra['earlier']==late,'input chain')
    def sources(names):
        return {k:digest(Path(k).read_bytes()) for k in names}
    check(late['code']==sources(['receiver/late.md','receiver/late.py']),'trial code')
    check(extra['source']==sources(['receiver/late.md','receiver/late.py','receiver/deploy.py',
                                    'receiver/repair.md','receiver/random_again.py']),'fallback code')
    check(pool['files']==sources(pool['files']),'proposal source')
    check(load(root/'cold32/seek/key')==pool and load(root/'32/seek/key')==buy,'main sources')
    w=pool['weights']['live']
    check(w==load(root/'cost63-live/steps.json')[-1]['weights'],'63-position weights')
    for folder in ('late','random-again','buy/seek','pool/seek','cold32/seek','32/seek'):
        check({f.name for f in (root/folder).glob('*.json')}==
              {f'{g}-{k}.json' for g in range(16) for k in signed.KINDS},'coverage '+folder)
    return tuple(w),digest(extra)


def check_times(clocks,modes,again):
    pieces=[clocks['early']]
    for key,opens in modes.items():
        names={'cold','old','none'}|{'retain-'+tag for tag in MODES}|{'grade-'+k for k in ENDPOINTS}
        if opens:
            names.add('reopen')
        check(set(clocks[key])==names,'timed operations')
        pieces+=list(clocks[key].values())
    check(set(clocks['late'])=={str(j) for j in range(25,33)},'individual timers')
    for part in clocks['late'].values():
        check(set(part)=={'select','grade'},'individual work')
        pieces+=list(part.values())
    check(again['peak']>0 and clocks['peak']>0 and min(again['total'])>=0,'resource records')
    check(all(len(v)==2 and min(v)>=0 for v in pieces),'time shape')
    for j,reading in enumerate(clocks['total']):
        check(sum(v[j] for v in pieces)<=reading+1.e-6,'timer containment')


def histories(x,y,n):
    u,v=substitute(x[:n],y[:n],set(range(16,n)))
    neutral=x[:16]+[[cmd//2*2 for cmd in word] for word in x[16:n]]
    check(VM.charges(neutral)==VM.charges(x[:n]),'withheld charges')
    return dict(replay=digest([u,v]),withheld=digest(neutral),charges=VM.charges(u)), \
           dict(old=(u,v),none=(x[:16],y[:16]),cold=(x[:n],y[:n]))


def measure_case(root,g,kind,w,decisions,agg):
    def get(folder):
        return load(root/folder/f'{g}-{kind}.json')
    late,times=get('late')
    supplement,again=get('random-again')
    check(supplement['earlier']==digest(late),'fallback source')
    msg=get('buy/seek')[0]
    tape=msg['tape']
    x,y=tape['x'],tape['y']
    grade.record_tape('seek',kind,tape,decisions)
    pool=get('pool/seek')[0]
    main=get('cold32/seek')[0]
    check(main['prefix']==digest([x,y]) and main['source']==digest(pool['choices']),'main decision')
    prior=get('32/seek')[0]
    check(prior['lock']==digest(msg['locks']),'solver lock')
    early=proposals(x[:16],y[:16],w)
    check(early==late['original'],'original reservoirs')
    original_pool(pool,16,early)
    fixed=early['top'][0]
    contradiction=first(fixed,x,y)
    check(contradiction==late['first'] and (not contradiction or contradiction>16),'first failure')
    bench=Bench(g,kind,x,y)
    check(digest(bench.truth)==late['goal']==main['truth']==prior['truth'],'fresh goals')
    check(tape['bill']==late['bill'],'purchase charge')
    agg['billing'].update(tape['bill'])
    agg['work'].update(early.get('counter',{}))
    agg['timers'].update(main=times['total'][0],supplement=again['total'][0])
    category=('none' if not contradiction else '17_24' if contradiction<=24 else '25_32')
    agg['cohort'][kind][category]+=1
    compact=dict(first=contradiction)
    reopened={}
    for n in (24,32):
        key=str(n)
        expected,matrix=histories(x,y,n)
        refreshed={name:proposals(u,v,w) for name,(u,v) in matrix.items()}
        for updated in refreshed.values():
            agg['work'].update(updated.get('counter',{}))
        if n==32:
            original_pool(pool,32,refreshed['cold'])
        check(refreshed['none']==early,'no reply')
        check(refreshed['old'].get('counter',{}).get('count')==early.get('counter',{}).get('count'),
              'old support')
        for field in ('top','plain','random','models','distances'):
            check(refreshed['old'].get(field)==early.get(field),'old evidence')
        state={name:select(early[name],x[:n],y[:n]) for name in MODES}
        expected.update(new=refreshed,state=state)
        models={name:updated['top'][0] for name,updated in refreshed.items()}
        models['frozen']=fixed
        for name in MODES:
            models['rescue-'+name]=survivor(early[name],state[name],fixed)
        random_first=survivor(early['random'],state['random'],early['random'][0])
        reopened[key]=state['top']['take'] is None
        if reopened[key]:
            agg['work'].update(refreshed['cold'].get('counter',{}))
        models['reopen']=models['cold'] if reopened[key] else models['rescue-top']
        scores={name:bench.score(model,*matrix.get(name,matrix['cold'])) for name,model in models.items()}
        check(dict(expected,scores=scores)==late['arms'][key],'matched late evidence and results')
        repaired=bench.score(random_first,*matrix['cold'])
        check(repaired==supplement[key],'random-first supplement')
        original=scores['rescue-random']
        result=agg['grades'][key][kind]
        result.update({name:s['hits'] for name,s in scores.items()})
        result.update(random_first=repaired['hits'],reopened=int(reopened[key]),
                      exhausted=int(state['random']['take'] is None),
                      fallback_difference=int(repaired['sha']!=original['sha']),
                      changed_by_fallback=sum(u!=v for u,v in zip(original['answers'],repaired['answers'])),
                      sign_changes=int(scores['frozen']['sign']!=bench.sign))
        for name in MODES:
            take=state[name]['take']
            result[name+'_retained']+=int(take is not None)
            result[name+'_later']+=int(take is not None and take>0)
        compact[key]=dict(take=[state[k]['take'] for k in MODES],original=original['hits'],
                          random_first=repaired['hits'],proof=digest(repaired))
        if n==32:
            for label,slot in [('live-16','frozen'),('live-32','cold')]:
                agree(scores[slot],main['scores'][label])
            for tag in ('prior','extended'):
                solver_model=msg['locks']['32']['graphs'][tag]['model']
                archived=prior['scores'][tag+'-32']
                pr=bench.score(solver_model,x,y)
                check(not min(pr['paid']),'32-compatible conventional')
                agree(pr,archived)
                result['solver_'+tag]+=pr['hits']
            full=refreshed['cold']
            fitted=scores['cold']
    check_times(times,reopened,again)
    check(set(late['late'])==set(map(str,range(25,33))),'individual coverage')
    for j in range(24,32):
        u,v=substitute(x,y,{j})
        update=proposals(u,v,w)
        agg['work'].update(update.get('counter',{}))
        score=bench.score(update['top'][0],u,v)
        check(late['late'][str(j+1)]==dict(updated=update,change=x[j]!=u[j],score=score),
              'individual substitution '+str(j+1))
        before=full.get('counter',{}).get('count',0)
        after=update.get('counter',{}).get('count',0)
        check(after>=before,'removing one constraint enlarged or preserved support')
        check(update['normalized']!=full['normalized'] and update['prefix']!=full['prefix'],'prefix')
        diff=sum(a!=b for a,b in zip(score['answers'],fitted['answers']))
        subset=agg['individual'][kind][str(j+1)]
        subset.update(inputs=1,enlarged=int(after>before),draws=int(full.get('models')!=update.get('models')),
                      features=int(full.get('distances')!=update.get('distances')),
                      graphs=int(fitted['sha']!=score['sha']),heads=int(fitted['sign']!=score['sign']),
                      behavior=int(diff>0),answers=diff,grade=int(score['hits']!=fitted['hits']),
                      improved=int(score['hits']>fitted['hits']),declined=int(score['hits']<fitted['hits']),
                      hit_delta=score['hits']-fitted['hits'])
    return compact


def run(root):
    weights,source=sources(root)
    kinds=signed.KINDS
    def per():
        return {k:Counter() for k in kinds}
    result=dict(source=source,billing=Counter(),work=Counter(),timers=Counter(),cohort=per(),
                grades={str(k):per() for k in (24,32)},
                individual={k:{str(i):Counter() for i in range(25,33)} for k in kinds},structural={})
    decisions={}
    for g in range(16):
        for k in kinds:
            try:
                row=measure_case(root,g,k,weights,decisions,result)
                if k in kinds[-2:]:
                    result['structural'][str(g)+'-'+k]=row
            except Exception as e:
                raise ValueError(f'{g}-{k}') from e
    result['work']={name:result['work'][name] for name in
                    ('draws','conditioning_word_positions','paid_check_steps','fork_evaluations',
                     'context_bits','rng_calls','random_contexts')}
    return result


if __name__=='__main__':
    print(wire(run(Path(sys.argv[1] if len(sys.argv)>1 else 'receiver/.cache'))).decode())
