"""Reconstruct the Probe service, including the retained state bytes."""
from collections import Counter,defaultdict
from itertools import combinations,product
import json
import math
import numpy as np
from gimbal.review import read_world as w, read_tape as tape, read_machine as machine


def require(flag,where):
    if not flag:
        raise ValueError(where)


CAPS=(16,20,24,32)
METHODS=('fresh','single','increment','cache','fast','final')
START=[[9*k]+w.OPEN[0][1:] for k in range(13)]
CTX=[(1,0,0,0,0)]+[(2,i,0,j,0)for i,j in product(range(2),repeat=2)]
CTX += [(3,*vec)for vec in product(range(2),repeat=4)]
CTX=np.array(CTX)
LOCAL=np.array(list(product(range(24),range(2),range(2))))
TRIALS=8*len(CTX)*len(LOCAL)


def calibrate(model,measured,side):
    # Use the stated binary64 dot product to identify bytes kept across calls.
    z=np.ravel(model)
    y=np.ravel(measured)
    h=z-z.mean()
    beta=np.dot(y-y.mean(),h)/max(np.dot(h,h),1.e-9)
    a=side*min(1.10,max(.90,side*beta))
    b=max(-.3,min(.3,y.mean()-a*z.mean()))
    return float(a),float(b)


def mass(a):
    m=np.max(a,axis=-1)
    terms=np.exp(a-m[...,None])
    denom=terms.sum(-1)
    return terms/denom[...,None],m+np.log(denom)


def commissioning(y):
    y=np.asarray(y[:13])
    raw=w.PROJ[:,w.OPEN[0]]
    attempts=[]
    for sign in (1.,-1.):
        slope=sign
        bias=0.
        for _ in range(4):
            err=y[:,None,:]-bias-slope*raw
            value=-np.sum(err*err,axis=-1)/(2*.32**2)
            p=value.argmax(-1)
            p[0]=0
            slope,bias=calibrate(raw[p],y,sign)
        prob,denom=mass(value)
        attempts.append((denom[1:].sum()+value[0,0],p,slope,bias,prob))
    _,p,a,b,probs=max(attempts,key=lambda t:t[0])
    noncommute=w.MUL!=w.MUL.T
    def merit(pair):
        i,j=pair
        u,v=p[i],p[j]
        coverage=int(np.count_nonzero(noncommute[u]|noncommute[v]))
        confidence=min(probs[i,u],probs[j,v])
        separation=np.max(abs(w.PROJ[w.MUL[u,v]]-w.PROJ[w.MUL[v,u]]))
        return noncommute[u,v],coverage==23,confidence>.9999,separation,confidence,coverage
    roots=max(combinations(range(1,13),2),key=merit)
    return p,a,b,roots


def hypotheses(x,p,roots):
    # Evaluate the rectangular support directly with integer transition tables.
    # A question can involve any two roots and at most one other key.
    keys,spots=np.divmod(np.asarray(x),9)
    local=np.where(np.isin(keys,roots),0,keys).max(1)
    require(np.all(np.isin(keys,(0,*roots))|(keys==local[:,None])),'local structure')
    r=np.zeros((4,3,len(CTX),len(LOCAL)),int)
    for j,q in enumerate(roots):
        r[j+1,0]=p[q]
        for b in range(2):
            r[j+1,1+b]=CTX[:,2*j+1+b,None]
    r[3,:,:,:]=LOCAL.T[:,None,:]
    mapping=np.full(13,3)
    mapping[[0,*roots]]=(0,1,2)
    orient=np.zeros((len(keys),len(CTX),len(LOCAL)),int)
    latch=np.zeros_like(orient)
    z=np.empty((*orient.shape,8),np.int8)
    for tick,kind in enumerate(mapping[keys].T):
        rot,side,clutch=r[kind].transpose(1,0,2,3)
        east=w.MUL[orient,rot]
        west=w.MUL[rot,orient]
        orient=np.where(latch==side,east,west)
        orient[:,0]=np.where(kind[:,None]!=0,rot[:,0],orient[:,0])
        latch^=clutch
        z[:,:,:,tick]=w.PROJ[orient,spots[:,tick,None,None]]
    return z,local


def prior():
    group=np.log(np.array([1.]+[.25]*4+[1/16]*16))
    local=np.full((13,len(CTX),len(LOCAL)),-np.inf)
    for j,(law,*_)in enumerate(CTX):
        permit=((LOCAL[:,2]==0)|(law==3))&((LOCAL[:,1]==0)|(law>1))
        local[:,j,permit]=-np.log(24.)-np.log(2.)*(law-1)
    return local,group


def encode(scores):
    return b''.join(a.astype('<f8',copy=False).tobytes() for a in scores)


def unpack(blob,n,x,y):
    require(len(blob)==209897 and blob[:65]==tag(x[:n],y[:n]),'increment memory')
    a=np.frombuffer(blob,offset=65,dtype='<f8')
    require(not np.isnan(a).any(),'invalid likelihood')
    return a[:-21].reshape(13,21,96).copy(),a[-21:].copy()


def add(scores,z,key,y,a,b):
    cond,ctx=scores
    log=-((a*z+b-np.array(y)[:,None,None,:])**2).sum(-1)/(2*.32**2)
    for t,l in zip(key,log):
        if t:
            cond[t]+=l
        else:
            require(np.all(l==l[:,:1]),'no local reference')
            ctx+=l[:,0]


def choose(scores,p,roots):
    local,group=scores
    conditional,log=mass(local)
    winner=int(np.argmax(mass(group+log.sum(0))[0]))
    law,*flags=CTX[winner].tolist()
    result=LOCAL[conditional[:,winner].argmax(-1)].copy()
    for j,k in enumerate(roots):
        result[k]=(p[k],flags[2*j],flags[2*j+1])
    if law==1 and tuple(result[1:,0])==tuple(range(1,13)):
        return w.D01
    return [law]+[result[1:,i].tolist() if law>i else [] for i in range(3)]


def tag(x,y):
    return bytes([len(x)])+w.sha([x,y]).encode()


def decisions(x,y):
    """Reconstruct alternatives from each prefix, including the incremental state."""
    require(x[:13]==START,'scan')
    p,alpha,beta,roots=commissioning(y)
    for j in range(2):
        i,k=roots[::1-2*j]
        require([u//9 for u in x[13+j]if u>=9]==[i,k,k],'root interventions')
    retained=b''
    previous=0
    out={}
    for n in CAPS:
        words=x[:n]
        raw=y[:n]
        z,key=hypotheses(words,p,roots)
        data=prior() if previous==0 else unpack(retained,previous,words,raw)
        add(data,z[previous:],key[previous:],raw[previous:],alpha,beta)
        state=tag(words,raw)+encode(data)
        single=choose(data,p,roots)
        a,b=alpha,beta
        for count in range(3):
            fresh=prior()
            add(fresh,z,key,raw,a,b)
            full=choose(fresh,p,roots)
            if count==0:
                require(encode(fresh)==state[65:] and full==single,'recomputed state')
            a,b=calibrate(w.signal(full,words)[0],raw,1 if a>0 else -1)
        out[n]=(single,full,state)
        retained=state
        previous=n
    return roots,out


def cache_mse(spec,x,y):
    raw=w.signal(spec,x)[0]
    a,b=w.ols(raw,y)
    return float(np.mean(np.square(raw*a+b-y)))


def perform(t,choice,mode,previous,memory,n):
    x,y=t['x'][:n],t['y'][:n]
    simple,full,state=choice
    reason='start'
    error=None
    output=None
    keep=b''
    if previous:
        require(memory[:65]==tag(x[:previous],y[:previous]),'state prefix tag')
        reason='reuse'
        if mode!='increment':
            old=json.loads(memory[65:])
            error=cache_mse(old,x,y)
            if error<=.135:
                output=old
            else:
                reason='rebuild'
    ticks=0
    if output is None:
        output=full if mode in ('fresh','cache','final')else simple
        ticks=TRIALS*(3*n if mode in ('fresh','cache','final') else
                      n-previous if mode=='increment' else n)
    if mode=='increment':
        keep=state
    if mode in ('fast','cache'):
        keep=tag(x,y)+w.binary(output)
    return output,keep,dict(action=reason,error=error,bytes=len(keep),prior=w.sha(memory),
                           memory=w.sha(keep),ticks=ticks)


def close(u,v):
    return np.allclose(u,v,rtol=0.,atol=2.e-12)


def prices(old,unit,goal):
    valid=w.eligible(unit,goal['fee'])
    w.eligible(goal['execution'])
    parts=[unit,goal['fee']] if old is None else [old,unit,goal['fee']]
    c={k:sum(v[k]for v in parts) for k in ('cpu','wall')}
    c['kib']=max(v['kib']for v in parts)
    return c,valid and c['cpu']<=20. and c['kib']<=512*1024


def check_deployment(v,s,x,y,goals,target,valid,proofs):
    b,z=v['body'],v['score']
    raw=machine.lower(s)
    require(raw==b['raw'] and b['s']==s,'choice')
    run=machine.Machine(raw)
    require(dict(run.metadata,raw=raw,s=s)==b,'D01 program')
    if b['sha'] not in proofs:
        proofs[b['sha']]=run.proof(s)
    paid,goal=run.release(x,goals,s)
    require(z['prefix']==w.sha([x,y]) and z['artifact']==b['sha'],'grade lock')
    require(goal.astype('<i2').tobytes().hex()==z['features'],'goal trits')
    a,bias=w.ols(paid,y)
    require(close(z['head'],[a,bias]),'head')
    layers,hits,q=w.quality(a*goal+bias,target)
    require(close(z['strata'],layers) and hits==z['hits'],'unbilled grade')
    require(z['ok'] is valid and close(z['q'],q if valid else 0.),'grade and eligibility')


def case(t,o,ref,proofs):
    truth,a,b=tape.verify(t,'probe')
    require(o['sha']==t['sha']==ref['sha'] and o['buy']==t['cost'],'pair')
    require(set(o['arms'])==set(METHODS),'methods')
    roots,d=decisions(t['x'],t['y'])
    require(list(roots)==t['work']['roots'],'commission')
    goals=w.goals(t['g'])
    target=a*np.concatenate([w.signal(truth,q)[0].ravel()for q in goals])+b
    flat=[]
    for mode in METHODS:
        sequence=o['arms'][mode]
        caps=CAPS if mode!='final' else (32,)
        require(set(sequence)==set(map(str,caps)),'service schedule')
        prev=0
        memory=b''
        prior=None
        old_hash=None
        for n in caps:
            v=sequence[str(n)]
            spec,state,pay=perform(t,d[n],mode,prev,memory,n)
            work=v['work']
            if pay['error'] is not None:
                require(close(work['error'],pay['error']),'cache residual')
                require((work['error']>.135)==(pay['action']=='rebuild'),'decision')
                pay['error']=work['error']
            require(work==pay,'memory or evaluation count')
            score=v['score']
            cost,punctual=prices(prior,v['charge'],score)
            require(v['cumulative']==cost,'cumulative costs')
            check_deployment(v,spec,t['x'][:n],t['y'][:n],goals,target,
                             t['ok'] and punctual,proofs)
            if mode=='fresh' and n in (16,32):
                require(ref['arms']['hub' if n==16 else 'hub-cold']['raw']==v['body']['raw'],
                        'recorded hub')
            if mode=='increment':
                require(v['body']==o['arms']['single'][str(n)]['body'],'fixed equivalence')
            if mode=='final':
                require(v['body']==o['arms']['fresh']['32']['body'],'final match')
            h=v['body']['sha']
            flat.append(dict(g=t['g'],k=t['k'],mode=mode,n=n,cpu=v['charge']['cpu']+score['fee']['cpu'],
                             cumulative=cost['cpu'],kib=cost['kib'],buy=t['cost']['cpu'],
                             fee=score['fee']['cpu'],evaluation=score['execution']['cpu'],
                             passed=score['ok'],quality=score['q'],hits=score['hits'],
                             memory=pay['bytes'],steps=pay['ticks'],action=pay['action'],key=h,
                             change=old_hash is not None and h!=old_hash,
                             error=pay['error']))
            prior=cost
            old_hash=h
            if mode in ('cache','increment','fast'):
                prev=n
                memory=state
    return flat


def plus(rows,k):
    return math.fsum(r[k]for r in rows)


def mean(rows,k):
    return plus(rows,k)/len(rows)


def report(rows):
    lookup={(r['g'],r['k'],r['n']):r for r in rows if r['mode']=='fresh'}
    result={}
    for mode in METHODS:
        group=[r for r in rows if r['mode']==mode]
        q=[v for v in group if v['n']==32]
        cost=plus(group,'cpu')
        end=plus(q,'buy')
        # Explicitly separate CPU for multiple releases vs just a final answer.
        matched=[lookup[v['g'],v['k'],32]for v in q]
        base=plus(matched,'cpu' if mode=='final' else 'cumulative')
        u=dict(calls=len(group),misses=sum(not r['passed'] for r in group),
               cost=round(cost,8),buy=round(end,8),head=round(plus(group,'fee'),8),
               judge=round(plus(group,'evaluation'),8),
               savings=round(1-cost/base,8),with_buy=round(1-(cost+end)/(base+end),8),
               peak_kib=max(r['kib']for r in group),max_bytes=max(r['memory']for r in group),
               written=sum(r['memory']for r in group),ticks=sum(r['steps']for r in group),
               actions=dict(Counter(r['action']for r in group)),changes=sum(r['change']for r in group))
        u['by_law']={k:dict(Counter(r['action'] for r in group if r['k']==k))
                     for k in w.KINDS}
        hard=[r for r in q if r['k'] in ('Frame','Clutch')]
        full=[lookup[r['g'],r['k'],32]for r in hard]
        budget=plus(hard,'cumulative')
        common=plus(hard,'buy')
        control=plus(full,'cpu' if mode=='final' else 'cumulative')
        u['structural']=dict(cost=round(budget,8),buy=round(common,8),
                             savings=round(1-budget/control,8),
                             with_buy=round(1-(budget+common)/(control+common),8))
        item={}
        agree=Counter()
        def gaps(r):
            return r['quality']-lookup[r['g'],r['k'],r['n']]['quality']
        for v in q:
            focus=[r for r in group if (v['g'],v['k'])==(r['g'],r['k'])]
            min_gap=min(map(gaps,focus))
            standard=lookup[v['g'],v['k'],32]
            reference=standard['cpu' if mode=='final' else 'cumulative']
            if v['cumulative']<=.8*reference and min_gap>=-.02:
                agree['release_only']+=1
            if v['cumulative']+v['buy']<=.8*(reference+v['buy']) and min_gap>=-.02:
                agree['with_buyer']+=1
        u['joint_per_tape']=dict(release=agree['release_only'],total=agree['with_buyer'])
        for n in sorted({r['n']for r in group}):
            current=[r for r in group if r['n']==n]
            differences=list(map(gaps,current))
            item[n]=dict(q=round(mean(current,'quality'),8),
                         mean_delta=round(math.fsum(differences)/len(current),8),
                         worst=round(min(differences),8),harm=sum(d<-.02 for d in differences),
                         changed=sum(r['key']!=lookup[r['g'],r['k'],r['n']]['key'] for r in current),
                         actions=dict(Counter(r['action']for r in current)),
                         by_law={k:round(mean([r for r in current if r['k']==k],'quality'),8)
                                 for k in w.KINDS})
        result[mode]=dict(u,deadlines=item)
    return result


def audit():
    proofs={}
    rows=[]
    for values in zip(*(w.archive(w.HERE,k)for k in ('buy-probe','service','hub-probe')),strict=True):
        rows.extend(case(*values,proofs))
    require(len(rows)==840,'complete coverage')
    residuals=[abs(r['error']-.135)for r in rows if r['error'] is not None]
    return dict(requests=len(rows),programs=len(proofs),all_state_checks=sum(proofs.values()),
                receipt=w.sha(rows),threshold_margin=min(residuals),
                max_release=max(r['cpu'] for r in rows),max_stream=max(r['cumulative']for r in rows),
                max_buy=max(r['buy']for r in rows),methods=report(rows))


if __name__=='__main__':
    print(json.dumps(audit(),sort_keys=True,separators=(',',':')))
