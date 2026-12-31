"""Restrict a donor to one byte, bind from scratch, then evaluate on a new recipient."""
from collections import Counter
from random import Random
import sys
import numpy as np
from work.route import require,digest,canonical
from .collect import archive,read,measure,host,interface
from .late import schedule
from .induce import forecast
from .predict import condition
from .syntax import rules
from .product import gram,TERMS,START
from .distill import emit
from .judge import evaluate,budget
from .quantize import optimize

EMPTY = 255


def send(m):
    weights=Counter()
    for (r,mask),v in zip(m['terms'],m['w'],strict=True):
        if v and (r,mask)!=START:
            weights[r]+=v
    chosen=min(weights,key=lambda j:(-weights[j],j)) if weights else EMPTY
    return bytes([chosen])


def site(g,k):
    s=host.site(g+108000,k)
    s['sets']=[sorted((a+3)%10 for a in subset) for subset in s['sets']]
    if k in host.LAWS[3:]:
        s['reverse']=1-host.site(g,k)['reverse']
    return s


def buy(g,k):
    s=site(g,k)
    r=Random(g+108000+300000)
    x=schedule()[:8]
    return dict(x=x,y=[host.reply(s,w,r.randrange(3)) for w in x],bill=interface.costs(x))


def fit(packet,x,y):
    require(type(packet) is bytes and len(packet)==1 and len(x)==len(y)==8,'transport')
    for w in x:
        interface.validate(w)
    selected=int(packet[0])
    weights=np.ones(1+len(rules())*2)
    if selected!=EMPTY:
        j=1+rules().index(selected)*2
        weights[j:j+2]*=12
    prior=(weights/weights.sum())[None,:]
    z=forecast(x,TERMS[1:])
    m,a,total=condition(x,z,np.array(y)^y[0],prior)
    g=gram()
    q=g@m[0]
    plan=optimize(g,q,float(q@m[0]))
    terms=[TERMS[i] for i in plan['v']]
    out=emit(terms,plan['w'])
    received=sum(w for t,w in zip(terms,plan['w']) if t[0]==selected and t!=START)
    return dict(packet=selected,model=out,plan=plan,prior=prior.tolist(),law=a.tolist(),
                weight=received,sha=digest(canonical([x,y])))


def run():
    donor=read('distill','challenge')
    def unit(g,k):
        d='Revise' if k=='Revise' else 'Choose'
        opposite='Choose' if d=='Revise' else 'Revise'
        def get(l):
            return donor[g,l]['caps']['16']['models']['weighted']
        token,c=measure(send,get(d))
        other,z=measure(send,get(opposite))
        wrong=bytes([token[0]^16]) if token[0]!=EMPTY else token
        deletion=bytes([EMPTY])
        packets=dict(intact=token,deleted=deletion,none=bytes([EMPTY]),wrong=wrong,
                     misleading=other,restore=send(get(d)))
        tape,bill=measure(buy,g,k)
        results={}
        for name,packet in packets.items():
            r,t=measure(fit,packet,tape['x'],tape['y'])
            results[name]=dict(record=r,cost=t)
        for i,j in [('intact','restore'),('deleted','none')]:
            require(results[i]['record']==results[j]['record'],'restoration')
        return dict(g=g,k=k,recipient=g+108000,donor=d,source=get(d)['sha'],alternative=get(opposite)['sha'],
                    tape=tape,cost=bill,send=c,mislead=z,bytes=len(token),fits=results)
    archive('recipient','tests',unit)


def grade():
    logs=read('recipient','tests')
    def case(g,k):
        v=logs[g,k]
        x,y=v['tape']['x'],v['tape']['y']
        s,w=site(g,k),host.goals(v['recipient'])
        target=[2*host.target(s,u) for u in w]
        out={}
        for name,z in v['fits'].items():
            a=z['record']
            require(a['sha']==digest(canonical([x,y])),'prefix')
            q=evaluate(a['model']['raw'],x,y,w,target)
            require(q['sha']==a['model']['sha'],'export')
            ok=all(budget(c) for c in (v['cost'],v['send'],v['mislead'],z['cost']))
            out[name]=dict(**q,credit=q['quality'] if ok else 0,eligible=ok)
        require(out['restore']==out['intact'] and out['none']==out['deleted'],'restore')
        return out
    def unit(g,k):
        out,c=measure(case,g,k)
        return dict(g=g,k=k,rows=out,cost=c)
    archive('grade-recipient','tests',unit)


if __name__=='__main__':
    {'run':run,'grade':grade}[sys.argv[1]]()
