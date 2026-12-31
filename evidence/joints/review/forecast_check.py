"""Independent reconstruction of simulated head refits, winners and deployments."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from random import Random
import gzip
import json
import sys
import numpy as np

if __package__:
    from . import selection_check as s
    from .second_selection_check import BUYERS as EXTRA
else:
    import selection_check as s
    from second_selection_check import BUYERS as EXTRA

BUYERS=s.BUYERS+EXTRA
METRICS=('plan','future','repeated','flat','scrambled','known')
EDITS=('plan_cut','plan_sham','plan_restore')
M=s.WIDTH
S=256
BASIS=[[3,4]]+[[j//2,j%2+2,9+16*k] for k in range(5) for j in range(4)]
LEVELS=s.HEADS
require=s.require


def uniforms():
    rng=np.random.Generator(np.random.PCG64(244006))
    quantiles=(np.arange(S)+rng.random(S))/S
    trials=np.array([rng.choice(21,size=16,replace=False) for _ in range(S)])
    uniforms=rng.random((S,16))
    require(np.all(np.diff(np.sort(trials,axis=1),axis=1)>0),'distinct later tests')
    return quantiles,trials,uniforms


def probabilities(n):
    # Flat lookup over (number of positive readings, number of feasible
    # questions, number both positive and feasible). Invalid rows stay NaN.
    i,j,k=np.indices((n+1,n+1,n+1))
    valid=(j>=k)&(i>=k)&((i-k)<=n-j)
    t,z,b=i[valid,None],j[valid,None],k[valid,None]
    p,q=LEVELS.T
    odds=q**b*(1-q)**(z-b)*p**(t-b)*(1-p)**(n-z-t+b)
    heads=np.full(((n+1)**3,2),np.nan)
    heads[valid.ravel()]=(odds@LEVELS)/odds.sum(axis=1,keepdims=True)
    return heads


def encode(bits):
    # Each bit position is a question. A repeated word still occupies a
    # different index when it appears more than once in a history.
    n=len(bits)
    return (np.left_shift(np.uint32(1),np.arange(n,dtype=np.uint32))@
            bits.astype(np.uint32))


def branches(posterior,basis,randomness,repeated=False):
    u,design,coin=randomness
    cdf=np.cumsum(posterior.ravel())
    cdf/=cdf[-1]
    draw=np.searchsorted(cdf,u,side='right')
    model,sensor=np.divmod(draw,18)
    index=np.broadcast_to(np.arange(16),design.shape) if repeated else design
    z=basis[index,model[:,None]]
    p=LEVELS[sensor[:,None],z.astype(int)]
    answer=coin<p
    return model,sensor,index,answer


def refit_indices(z,y,future,index,reply):
    # All 256 scenarios and candidates at once via intersections of
    # separate bitsets for questions and positive outcomes.
    width=33
    tests=np.left_shift(np.uint32(1),index.astype(np.uint32))
    occupied=np.bitwise_or.reduce(tests,axis=1)
    positive=np.bitwise_or.reduce(tests*reply,axis=1)
    code=encode(future)
    feasible=np.bitwise_count(code[None,:]&occupied[:,None])
    both=np.bitwise_count(code[None,:]&positive[:,None])
    observed=z.astype(np.uint32)
    initial=(observed.sum(0,dtype=np.uint32)*width+np.array(y,np.uint32)@observed)
    total=np.bitwise_count(positive).astype(np.uint32)+sum(y)
    flat=initial+(width*width*total[:,None])+width*feasible.astype(np.uint32)+both
    return flat


def difference(context,z,y,early,catalog,draw):
    model,sensor,index,reply=draw
    head=context.head32[refit_indices(z,y,catalog,index,reply)]
    p,q=LEVELS[sensor].T
    # Obtain the joint probability of each binary outcome pair from
    # the two marginal frequencies and their intersection. Sum the
    # square-loss difference separately on each candidate output bin.
    share=context.freq
    intersection=context.pairs[model,:]
    D=p[:,None]*share+(q-p)[:,None]*intersection
    whole=p+(q-p)*share[model]
    num=np.zeros((len(model),M))
    for i,prob,moment in ((0,1-share,whole[:,None]-D),(1,share,D)):
        a=early[:,i]
        b=head[:,:,i]
        num+=(b-a)*((a+b)*prob-2*moment)
    result=num.mean(0),num.std(0)
    require(np.all(np.isfinite(result)),'unreachable count key')
    return result


def estimate(profiles,tag):
    if tag=='known':
        # The supplied mass allocates the full .4 joint prior to the
        # parity and singleton-veto orbits, equally.
        return s.prior([0.,0.,0.,0.,.5,.5,0.])
    key={'flat':'uniform','scrambled':'late_shuffled'}.get(tag,'late')
    return s.prior(profiles[key])


class Context:
    def __init__(self):
        self.design=s.synthetic()
        self.goals=s.matrix(self.design).astype(float)
        self.freq=self.goals.mean(0)
        self.pairs=self.goals.T@self.goals/len(self.goals)
        self.basis=s.matrix(BASIS)
        self.random=uniforms()
        self.head32=probabilities(32)
        require(len(np.unique(encode(self.basis)))==M,'basis separates')
        require(np.array_equal(self.freq,self.pairs.diagonal()),'pair counts')

    def forecast(self,x,y,profiles):
        require(len(x)==len(y)==16,'only first 16')
        z=s.matrix(x)
        likelihood=s.counts(z,y)
        early=(likelihood@LEVELS)/likelihood.sum(1,keepdims=True)
        out={}
        for tag in ('plan','flat','scrambled','known'):
            prior=estimate(profiles,tag)
            w=likelihood*prior[:,None]
            w/=w.sum()
            mass=w.sum(axis=1)
            shapes=s.groups(mass)
            pair=s.pair(shapes)
            ids=s.members('full' if tag=='known' else 'live',pair)
            # Direct target function on the public integration distribution.
            mu=mass@early[:,0]+self.goals@(mass*(early[:,1]-early[:,0]))
            base=np.square(early[:,0]+self.goals*(early[:,1]-early[:,0])-mu[:,None]).mean(0)
            def consider(name):
                catalog=z if name=='repeated' else self.basis
                draw=branches(w,catalog,self.random,name=='repeated')
                change=difference(self,z,y,early,catalog,draw)
                out[name]=Prediction(mass,shapes,pair,ids,base,draw,change,early,
                                     1. if name=='future' else .5)
            consider(tag)
            if tag=='plan':
                consider('repeated')
                out['future']=Prediction(mass,shapes,pair,ids,base,out['plan'].draw,
                                          (out['plan'].change,out['plan'].sd),early,1.)
        return out


class Prediction:
    def __init__(self,mass,shapes,pair,ids,base,draw,change,head,alpha):
        self.mass=mass
        self.shapes=shapes
        self.pair=pair
        self.ids=ids
        self.base=base
        self.draw=draw
        self.change,self.sd=change
        self.head=head
        self.alpha=alpha
        self.loss=base+alpha*self.change
        self.index=int(ids[np.argmin(np.round(self.loss[ids],12))])
        self.now=int(ids[np.argmin(np.round(base[ids],12))])


def append_hashes(*arrays):
    return sha256(b''.join(a.tobytes() for a in arrays)).hexdigest()


def declared_heads():
    # Auxiliary byte-compatibility path only. Preserve the published
    # arithmetic order and layout, separate from the independent lookup.
    heads=np.empty((33,33,33,2))
    p,q=LEVELS.T
    n,k=np.indices((33,33))
    hits=k[...,None]
    misses=(n-k)[...,None]
    for t in range(33):
        mass=p**np.maximum(0,t-hits)*(1-p)**np.maximum(0,32-t-misses)
        mass*=q**hits
        mass*=(1-q)**np.maximum(0,misses)
        heads[t]=(mass@LEVELS)/mass.sum(-1,keepdims=True)
    return heads.reshape(-1,2)


def channels(z,y,prior):
    w=np.repeat((prior/18)[:,None],18,axis=1)
    for row,b in zip(z,y):
        probability=LEVELS.T[row.astype(int)]
        w*=probability if b else 1-probability
        w/=w.sum()
    return w


def wire_head(z,y):
    n=z.sum(0)
    p=np.asarray(y,float)@z
    events=np.stack([16-n-sum(y)+p,sum(y)-p,n-p,p],axis=1)
    a,b=LEVELS.T
    weight=np.exp(events@np.log(np.array([1-a,a,1-b,b])))
    return (weight@LEVELS)/weight.sum(1,keepdims=True)


def shadow(context,slot,z,y,pi,raw32):
    # Serialize the independently reconstructed integer scenario table
    # and binary64 objective in reference summation order.
    record=context[0]
    pred=context[1]
    true,rate,tasks,reply=pred.draw
    ids=pred.ids
    repeated=slot=='repeated'
    state=channels(z,y,estimate(pi,slot))
    require(s.near(pred.mass,state.sum(1))<1e-11,'likelihood')
    expected=np.searchsorted(state.ravel().cumsum(),record.random[0]*state.ravel().cumsum()[-1],side='right')
    require(np.array_equal(expected,true*18+rate),'simulated hypotheses')
    a,b=(state@LEVELS).T
    targets=a.sum()+record.goals@(b-a)
    early=wire_head(z,y)
    i,j=early.T
    final=record.goals
    initial=(i*i-2*i*targets.mean()+targets@targets/len(targets)+(j-i)*(
        (i+j)*record.freq-2*(targets@final)/len(targets)))[ids]
    catalog=z if repeated else record.basis
    positions=refit_indices(z[:,ids],y,catalog[:,ids],tasks,reply)
    h=raw32[positions]
    f=record.freq[ids]
    low=LEVELS[rate,0,None]
    slope=LEVELS[rate,1,None]-low
    mu=low+slope*record.freq[true,None]
    xy=low*f+slope*record.pairs[np.ix_(true,ids)]

    def term(x,y):
        return x*(x-2*mu)+(y-x)*((x+y)*f-2*xy)
    d=term(h[:,:,0],h[:,:,1])-term(early[ids,0],early[ids,1])
    values=initial+pred.alpha*d.mean(0)
    winner=int(np.argmin(np.round(values,12)))
    require(ids[winner]==pred.index,'winning index')
    error=max(s.near(pred.base[ids],initial),s.near(pred.change[ids],d.mean(0)),
              s.near(pred.sd[ids],d.std(0)),s.near(pred.loss[ids],values),
              s.near(pred.head[ids],early[ids]))
    return dict(posterior=append_hashes(state),scenarios=append_hashes(true,rate,reply),
                membership=append_hashes(ids),risk_vector=append_hashes(values),
                continuations=append_hashes(h[:,winner])),error


def results(context,x,y,profiles,raw32):
    choices=context.forecast(x,y,profiles)
    z=s.matrix(x)
    forecasts={}
    error=0.
    for slot,r in choices.items():
        j=r.index
        tag=dict(flat='flat',scrambled='scramble',known='known').get(slot,'seeker')
        hashes,e=shadow((context,r),slot,z,y,profiles,raw32)
        error=max(error,e)
        forecasts[slot]=dict(index=j,baseline=r.now,prior=tag,pair=r.pair,count=len(r.ids),
             draws=S,simulations=16*S,refits=S*len(r.ids),risk=float(r.base[j]),
             change=float(r.change[j]),spread=float(r.sd[j]),score=float(r.loss[j]),
             winning_head=r.head[j].tolist(),**hashes)
    return forecasts,error


def archive(root,tag):
    rows=json.loads(gzip.decompress((root/(tag+'.json.gz')).read_bytes()))
    order=[(g,k) for g in range(340200,340208) for k in s.LAWS]
    require([(r['g'],r['k']) for r in rows]==order,'roster '+tag)
    return rows


def compute(root,progress=None):
    # Open training and purchased records only. Strip down to the
    # committed early data plus practice priors at the solver interface.
    training=json.loads((root/'learning.json').read_bytes())
    c=Context()
    h32=declared_heads()
    valid=np.isfinite(c.head32[:,0])
    require(s.near(h32[valid],c.head32[valid])<1.e-12,'table arithmetic')
    expect={}
    for buyer in ('seeker','info','flat','known','scramble','blind','coverage','challenge'):
        for item in archive(root,'tapes-'+buyer):
            data=item['data']
            x=[w.copy() for w in data['x'][:16]]
            y=data['y'][:16]
            profiles=training[item['g']-340200]['priors']
            key=s.digest([x,y,profiles])
            if key not in expect:
                detail,err=results(c,x,y,profiles,h32)
                expect[key]=dict(choices=detail,error=err)
        if progress:progress(buyer,expect)
    return expect


@lru_cache(maxsize=4096)
def table(route,masks,cut):
    # Sixteen-setting truth table. This implementation neither compiles
    # nor runs a production graph. Instruction layouts are checked separately.
    result=[]
    for token in range(88):
        keep=0
        for assignment in range(16):
            if token<8:
                i,b=divmod(token,2)
                if route and i>0 and b:i=1+i%3
                bit=(assignment>>i&1)==b
            else:
                k,u=divmod(token-8,16)
                i,j=divmod(u,4)
                a=assignment>>i&1
                b=a if cut else assignment>>j&1
                bit=masks[k]>>(2*a+b)&1
            if bit:keep|=1<<assignment
        result.append(keep)
    return tuple(result)


def apply(allow,words):
    output=[]
    for w in words:
        live=65535
        for t in w:live&=allow[t]
        output.append(int(live!=0))
    return output


def meter(x):
    total=sum(map(len,x))
    return dict(actions=total+2*len(x),tokens=total,requests=len(x),resets=len(x),
                fields=sum(3 if j>=8 else 2 for w in x for j in w))


def recreate(g,case,orders):
    # Assessment only, after early decisions. Separate from all forecast inputs.
    r=Random(g)
    mesh=tuple(6 if r.getrandbits(1) else 9 for _ in range(5))
    stop=tuple(15^(1<<r.randrange(4)) for _ in range(5))
    p=r.choice((1,3,5))
    q=20-r.choice((1,3,5))
    reverse=bool(r.getrandbits(1))
    if case in ('Plain','Reverse'):reverse=case=='Reverse'
    if reverse:p,q=20-p,20-q
    parts={'Mesh':mesh,'Stop':stop}.get(case,(15,)*5)
    bits=apply(table(case=='Rewire',parts,False),orders)
    return [q if bit else p for bit in bits]


def check_tape(t):
    x,y=t['data']['x'],t['data']['y']
    require(len(x)==len(y)==32 and x[:2]==[[],[0,1]],'tape')
    for w in x:s.check_word(w)
    require(all(type(j)==int and j in (0,1) for j in y),'answers')
    require(t['sha']==s.digest([x,y]),'tape hash')
    for n in (1,2,4,8,16,32):
        require(t['bill'][str(n)]==meter(x[:n]),'price')
    require(t['within']==(s.eligibility(t['cost']) and meter(x)['actions']<=256),'buyer limit')
    raw=recreate(t['g'],t['k'],x)
    r=Random(t['g']+100000)
    require(y==[int(r.random()<num/20) for num in raw],'real replies')


def goal_words(g,exclude):
    r=Random(g+200000)
    seen=set()
    def next_word(i):
        while True:
            length=r.randint(3,6)+(4 if i>=128 else 0)
            slots=r.sample(range(4),r.randrange(3))
            w=[2*slot+r.getrandbits(1) for slot in slots]
            for _ in range(length-len(w)):
                k=r.randrange(5)
                a,b=r.sample(range(4),2)
                w.append(8+16*k+4*a+b)
            r.shuffle(w)
            key=tuple(w)
            if key not in seen:
                seen.add(key)
                return w
    initial=[next_word(i) for i in range(256)]
    x=initial.copy()
    for i,w in enumerate(initial):
        if tuple(w) in exclude:
            while True:
                alt=next_word(i)
                if tuple(alt) not in exclude:
                    x[i]=alt
                    break
    return initial,x


def fit_head(z,y):
    # Refit from an independent ordered product over just this graph.
    probability=LEVELS.T[np.asarray(z)]
    weight=np.where(np.array(y)[:,None],probability,1-probability).prod(axis=0)
    return weight@LEVELS/weight.sum()


def deploy(fit,grades,tape,test,cut=False):
    x,y=tape['data']['x'],tape['data']['y']
    allow=table(fit['shift'],tuple(fit['masks']),cut)
    paid=apply(allow,x)
    fresh=apply(allow,test['x'])
    truth=np.asarray(test['truth'])/20
    values=[]
    for stage,n in (('16',16),('frozen',32)):
        row=grades[stage]
        require(row['prefix']==s.digest([x[:n],y[:n]]) and row['hash']==fit['hash'],'frozen')
        require(row['fit_z']==paid[:n] and row['z']==fresh,'actual clean outputs')
        heads=fit_head(paid[:n],y[:n])
        s.near(row['head'],heads)
        ok=s.eligibility(row['cost']) and fit['within'] and tape['within']
        require(ok==row['within'],'grade eligibility')
        loss=(truth-heads[fresh])**2
        Q=1-loss.mean() if ok else 0.
        long=1-loss[128:].mean() if ok else 0.
        s.near([Q,long],[row['q'],row['long']])
        values.append((float(Q),float(long),heads))
    return values


def check_record(expected,published):
    error=0.
    for k,v in expected.items():
        if k in ('risk','change','score','spread','winning_head'):
            error=max(error,s.near(v,published[k]))
        else:
            require(v==published[k],'forecast '+k)
    return error


def check_setup(record):
    work=record['detail']
    source=[[i==s.WIDTH-1,list(m)] for i,m in enumerate(s.MASKS)]
    require(work==dict(structures=M,ends=s.ENDS[:-1].tolist(),groups=list(map(list,s.CLASSES)),
                integration=2048,digest=s.digest(s.synthetic()),proposals=s.digest(source),
                setup_bytes=M*(89*2+(2048+1)*8),draws=S,products=M*M*2048,
                future_bytes=(M*M+33**3*2+S*33)*8+21*M,stream=append_hashes(*uniforms())),
                'setup')
    s.eligibility(record['cost'])


def qcomparison(totals,group,baseline,price):
    # Preserve outcome distinctions rather than just a mean change.
    a,b=group
    before,after=baseline
    name=price
    totals[name+'_cases']+=1
    for label,w,old in (('early',a,before),('frozen',b,after)):
        stem=name+'_'+label
        difference=w[0]-old[0]
        totals[stem+'_wins']+=int(difference>1e-12)
        totals[stem+'_losses']+=int(difference< -1e-12)
        totals[stem+'_sum_change']+=difference
        totals[stem+'_sum_long_change']+=w[1]-old[1]
        totals[stem+'_heads']+=int(abs(w[2]-old[2]).max()>1e-12)


def check_case(expected,record,replay,baseline,old_grades,tape,test,totals,comparisons):
    x,y=tape['data']['x'],tape['data']['y']
    check_tape(tape)
    key=s.digest([x[:16],y[:16]])
    require(s.digest(test['x'])==test['digest']==replay['goals']==old_grades['goals'],'goal lock')
    require(recreate(test['g'],test['k'],test['x'])==test['truth'],'goal truth')
    s.near(replay['sentinel'],1-np.mean((1-np.array(test['truth'])/10)**2))
    require(tape['sha']==record['sha']==replay['sha']==baseline['sha']==old_grades['sha'],'buyer lock')
    require(set(record['arms'])==set(replay['arms'])==set(METRICS+EDITS),'arms')
    structure=baseline['arms']['live']['16']
    s.graph(structure,structure['info']['index'])
    previous=deploy(structure,old_grades['arms']['live'],tape,test)
    req=expected['choices']
    summary=record['arms']['plan']['16']
    max_error=expected['error']
    scores={}
    for tag in METRICS+EDITS:
        trial=record['arms'][tag]
        grade=replay['arms'][tag]
        require(set(trial)=={'16'} and set(grade)=={'16','frozen'},'readout order')
        step=trial['16']
        require(step['prefix']==key,'16-only lock')
        if tag in METRICS:
            p=req[tag]
            max_error=max(max_error,check_record(p,step['info']))
            s.graph(step,p['index'])
            baseline_name={'flat':'uniform','scrambled':'shuffled'}.get(tag,'live')
            if tag!='known':
                prior=baseline['arms'][baseline_name]['16']
                require(p['baseline']==prior['info']['index'],'recovered baseline')
            totals['plans']+=1
            totals['draws']+=p['draws']
            totals['simulated_replies']+=p['simulations']
            totals['refits']+=p['refits']
            totals['proposals']+=p['count']
            totals['changed_baseline']+=int(p['index']!=p['baseline'])
            totals['negative_scores']+=int(p['score']<0)
        else:
            edit=tag[5:]
            s.graph(step,req['plan']['index'],'intact' if edit=='restore' else edit,summary)
        scores[tag]=deploy(step,grade,tape,test,tag=='plan_cut')
        totals['graphs']+=1
        totals['grades']+=2
        totals['fit_disqualified']+=int(not step['within'])
        totals['grade_disqualified']+=sum(int(not e['within']) for e in grade.values())
        totals['fit_cpu']+=step['cost']['cpu']
        totals['grade_cpu']+=sum(e['cost']['cpu'] for e in grade.values())
        for stage in ('16','frozen'):
            if tag in ('plan_sham','plan_restore'):
                reference=replay['arms']['plan'][stage]
                for field in ('head','fit_z','z'):
                    require(grade[stage][field]==reference[field],tag+' identity')
    require(req['plan']['scenarios']==req['future']['scenarios'],'paired draws')
    require(req['plan']['posterior']==req['future']['posterior']==req['repeated']['posterior'],
            'fixed prior')
    changed=summary['hash']!=structure['hash']
    require(changed==(req['plan']['index']!=req['plan']['baseline']),'graph identity')
    totals['plan_edits']+=int(changed)
    totals['cases']+=1
    totals['actions']+=meter(x)['actions']
    totals['fields']+=meter(x)['fields']
    totals['buyer_cpu']+=tape['cost']['cpu']
    totals['buy_disqualified']+=int(not tape['within'])
    law=test['k']
    summary=comparisons[law]
    qcomparison(summary,scores['plan'],previous,'all')
    if changed:qcomparison(summary,scores['plan'],previous,'edits')
    for tag in ('future','repeated','flat','scrambled','known'):
        summary[tag+'_edits']+=int(req[tag]['index']!=req[tag]['baseline'])
    return max_error


def saved(root):
    return {b:archive(root,'tapes-'+b) for b in BUYERS}


def assess(root,expected):
    training=json.loads((root/'learning.json').read_bytes())
    goals=archive(root,'goals')
    tapes=saved(root)
    for h in range(8):
        group=slice(h*5,h*5+5)
        first={tuple(w) for buyer in s.BUYERS for t in tapes[buyer][group] for w in t['data']['x']}
        extra={tuple(w) for buyer in EXTRA for t in tapes[buyer][group] for w in t['data']['x']}
        initial,final=goal_words(h+340200,first)
        require(all(r['x']==final and r['initial']==initial for r in goals[group]),'goal design')
        require(not extra.intersection(map(tuple,final)),'new purchase overlap')
    summary=Counter()
    files={}
    by_buyer={}
    error=0.
    comparisons={k:Counter() for k in s.LAWS}
    seen={}
    for buyer in BUYERS:
        totals=Counter()
        tag='forecast-'+buyer
        for name in ('forecast-'+buyer,'grade-forecast-'+buyer):
            path=root/(name+'.json.gz')
            files[path.name]=sha256(path.read_bytes()).hexdigest()
        setup=json.loads((root/(tag+'-setup.json')).read_bytes())
        require(len(setup)>0,'no setup')
        for q in setup:
            check_setup(q)
            totals['setups']+=1
            totals['setup_cpu']+=q['cost']['cpu']
        data=zip(tapes[buyer],archive(root,tag),archive(root,'grade-'+tag),
                 archive(root,'learned-'+buyer),archive(root,'grade-learned-'+buyer),
                 goals,strict=True)
        for tape,fit,grade,old,previous,test in data:
            h=fit['g']-340200
            practice=training[h]
            require(practice['h']==h and fit['practice']==s.digest(practice),'prior binding')
            trial=tape['data']
            key=s.digest([trial['x'][:16],trial['y'][:16],practice['priors']])
            target=expected[key]
            try:
                maximum=check_case(target,fit,grade,old,previous,tape,test,totals,comparisons)
            except Exception as exc:
                raise ValueError((buyer,fit['g'],fit['k'])) from exc
            error=max(error,maximum)
            # Equivalent paid prefixes including priors imply identical
            # simulated choices even with a different measured suffix.
            seen.setdefault(key,set()).add(tape['sha'])
        summary.update(totals)
        by_buyer[buyer]=dict(cases=totals['cases'],plan_edits=totals['plan_edits'],
                             refits=totals['refits'])
    return dict(files=files,counters=summary,error=error,unique_prefixes=len(seen),
                distinct_suffix_tests=sum(len(v)>1 for v in seen.values()),
                by_buyer=by_buyer,comparisons=comparisons)


if __name__=='__main__':
    root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]
    print(json.dumps(assess(root,compute(root)),indent=2,allow_nan=False))
