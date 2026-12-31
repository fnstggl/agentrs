"""Charge repeated decisions, preventing later prefix access by the service call."""
import sys,json
import numpy as np
from .records import read,archive,require,digest,canonical,measure,total,eligible,FIRST
from . import bank,guide,pool,host,grade,port
from .compile import emit
from .revise import priors
from .fit import single

TIMES=(4,8,16,32)
MODES=('retain','erase','cache','fresh','memo','incremental','final','early')


def errors(p,x,y):
    m,w=p
    v=np.array(x)
    if not m:
        out=(v>>w[0])&1
    else:
        old=np.zeros_like(v)
        old[:,1:]=v[:,:-1]
        active=np.ones((3,*v.shape),int)
        for i in range(5):
            a=old if m==2 and i<2 else v
            c=np.stack([(a>>j)&1 for j in w[6*i:6*i+6]])
            active=(active&c[::2])|np.roll(active&c[1::2],1,axis=0)
        out=active.max(0)
    return int(np.sum(out!=(np.array(y)^y[0][0])))


def refresh(x,y,mem):
    spec,w=single(x,y)
    if not w['error']:
        return dict(mode=0,offers=[spec[1]],errors=[0],center=0,work=w)
    mode=1 if np.any(np.asarray(y)[:,0]^y[0][0]) else 2
    r=np.random.default_rng([68512,len(x)])
    prev=mem.get('keep',[]) if mem.get('mode')==mode else []
    offers=prev+[r.permutation(30).tolist() for _ in range(8)]
    loss=[errors([mode,p],x,y) for p in offers]
    return dict(mode=mode,offers=offers,errors=loss,center=None,work=dict(fresh=8,retained=len(prev)))


def retain(group,x,y,par,mode):
    m=group['mode']
    if not m or mode=='erase':
        return {}
    p=group['offers']
    value=np.zeros(len(p))
    if mode=='retain':
        _,s,a=guide.affinity(x,y,par)
        value=bank.score(p,m,s,a)
    ordered=sorted(range(len(p)),key=lambda j:(group['errors'][j],-value[j]))
    keep=[]
    for i in ordered:
        if p[i] not in keep:
            keep.append(p[i])
            if len(keep)==8:
                break
    return dict(mode=m,keep=keep)


def incremental(x,y,mem):
    mask=mem.get('mask',port.FULL)
    instant=mem.get('instant',False)
    h=y[0][0]
    for a,b in zip(x[mem.get('n',0):],y[mem.get('n',0):]):
        instant=instant or b[0]!=h
        for setting,response in zip(a,b):
            mask&=setting if response^h else ~setting
    status=[int(bool(mask)),(mask&-mask).bit_length()-1 if mask else int(instant)]
    if mem.get('status')==status:
        issue=mem['issue']
        cached=True
    else:
        if mask:
            issue=emit([0,[status[1]]])
        elif instant:
            issue=pool.build([4,[[0]*30,[1]*30,[14]]])
        else:
            issue=pool.build([4,[[2]*30,[3]*30,pool.threshold(pool.marginals(),5)]])
        cached=False
    return issue,dict(mask=mask,instant=instant,status=status,n=len(x),issue=issue),dict(cached=cached)


def decide(x,y,raw,par,method):
    mem=json.loads(raw)
    info={}
    output={}
    if method=='early':
        spec=single(x,y)[0] if x else [0,[0]]
        issue=emit(spec)
    elif method=='incremental':
        issue,output,info=incremental(x,y,mem)
    elif method=='memo' and 'issue' in mem and not errors(mem['issue']['spec'],x,y):
        issue=mem['issue']
        output=mem
        info=dict(cached=True)
    else:
        cheap=method in ('retain','erase','cache')
        group=refresh(x,y,mem) if cheap and len(x)>4 else bank.generate(x,y,'block')
        spec,w=bank.pick(x,y,group,par,'guided')
        issue=emit(spec)
        info=dict(chosen=w,work=group['work'],offers=digest(canonical(group['offers'])))
        if cheap:
            output=retain(group,x,y,par,method)
        if method=='memo' and w['error']==0:
            output=dict(issue=issue)
    saved=canonical(output)
    return issue,saved,info


def unit(t,params):
    methods={}
    par,pc=params
    for m in MODES:
        calls={}
        state=b'{}'
        charge=[] if m in ('early','incremental') else [pc]
        for n in ((32,) if m=='final' else ((0,1,2) if m=='early' else TIMES)):
            x,y=t['x'][:n],t['y'][:n]
            (z,data,detail),cost=measure(decide,x,y,state,par,m)
            charge.append(cost)
            calls[n]=dict(z,prefix=digest(canonical([x,y])),detail=detail,build=cost,
                          cost=total(*charge),pre=digest(state),post=digest(data),storage=len(data))
            state=data
        methods[m]=calls
    return dict(g=t['g'],k=t['k'],sha=t['sha'],load=pc,methods=methods)


def evaluate(t,z):
    require(t['sha']==z['sha'],'tape')
    g,k=t['g'],t['k']
    goal=host.goals(g)
    actual=host.response(*host.device(g,k),goal)
    arms={}
    for m,calls in z['methods'].items():
        fees=[]
        scores={}
        for n in sorted(map(int,calls)):
            a=calls[str(n)]
            out=grade.grade_one(t,a,n,goal,actual)
            fees.append(out['fee'])
            cost=total(a['cost'],*fees)
            out.update(cumulative=cost,moves=26*n)
            if not eligible(cost):
                out.update(ok=False,q=0.)
            scores[n]=out
        arms[m]=scores
    return dict(g=g,k=k,sha=t['sha'],arms=arms)


if __name__=='__main__':
    t=read('buy-uniform')
    if sys.argv[1]=='fit':
        params={g:priors(g)['guided'] for g in range(FIRST,FIRST+8)}
        archive('service',lambda g,k:unit(t[g,k],params[g]))
    elif sys.argv[1]=='grade':
        z=read('service')
        archive('grade-service',lambda g,k:evaluate(t[g,k],z[g,k]))
    else:
        raise ValueError('action')
