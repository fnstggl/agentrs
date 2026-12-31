"""Cross the search criterion and the criterion used to choose a final program."""
from functools import lru_cache
import ctypes as ct
import sys
import numpy as np
from . import guide,forecast,search
from .fit import lag_control
from .records import read,archive,require,digest,canonical,measure,total,CACHE,FIRST

COEF=.35
ARMS=('anchor','initial','release','rank','paid','no-info','displaced','repeat-anchor',
      'anchor-cut','anchor-sham','anchor-restore','anchor-cold','paid-cold','no-info-cold')


@lru_cache(None)
def native():
    fn=ct.CDLL(str(CACHE/'preserve.so')).keep
    p,i=ct.c_void_p,ct.c_int
    fn.argtypes=[i,p,p,p,p,i,i,ct.c_double,p,p]
    fn.restype=i
    return fn


def generate(x,y,theta,kind,weight):
    starts,steps=6,2048
    prefix=digest(canonical([x,y]))
    i,errors,control=lag_control(x,y)
    if control:
        return dict(control=[i,[]],errors=errors,prefix=prefix)
    initial,log=guide.offer(x,y,theta,kind,starts)
    a,b=search.inputs(x,y)
    f=forecast.features(a[None],b[None],guide.KEYS,30)[0]
    prob=forecast.forward(f,theta)[2] if kind!='disabled' else np.full((900,4),.25)
    require(guide.train.signature(prob)==log['logits'],'score')
    out=np.empty((2*starts,33),np.int32)
    z=np.zeros((2*starts,3))
    code=native()(len(x),a.ctypes.data,b.ctypes.data,prob.ctypes.data,
                  initial.ctypes.data,starts,steps,weight,out.ctypes.data,z.ctypes.data)
    require(code==0,'value')
    return dict(log,terminal=out.tolist(),scores2=z.tolist(),search_weight=weight,prefix=prefix,
                tested=2*starts*(steps+1),initial_model=guide.train.signature(*theta))


def choose(bank,rank,edit=''):
    prefix=bank['prefix']
    if 'control' in bank:
        return guide.issue(bank['control'],bank,prefix,edit)
    options=bank['terminal']
    metrics=np.array(bank['scores2'])
    if rank=='first':
        options=[[i,*v,int(e),0] for (i,v),e in zip(
              [(m,v) for m,d in enumerate(bank['initial'],2) for v in d],metrics[:,0],strict=True)]
    coeff=COEF if rank=='retain' else 0.
    value=np.array([v[31] for v in options])-coeff*metrics[:,2]
    index=int(value.argmin())
    row=options[index]
    work=dict(bank,terminal=options,rule=rank,rank=index,loss=row[31],selection=value.tolist())
    return guide.issue([row[0],row[1:31]],work,prefix,edit)


def unit(t,params):
    arms={}
    for n in (16,32):
        x,y=t['x'][:n],t['y'][:n]
        jobs=[('true',COEF,[('anchor','retain')]),
              ('true',0.,[('paid','paid')]),('disabled',COEF,[('no-info','retain')])]
        if n==16:
            jobs[0][2].extend([('release','paid'),('initial','first')])
            jobs[1][2].append(('rank','retain'))
            jobs.extend([('shift',COEF,[('displaced','retain')]),
                         ('true',COEF,[('repeat-anchor','retain')])])
        for kind,weight,actions in jobs:
            par,load=params[kind if kind!='disabled' else 'true',10000]
            z,fee=measure(generate,x,y,par,kind,weight)
            if n==16 and actions[0][0]=='anchor':
                actions.extend([('anchor-'+m,'retain') for m in ('cut','sham','restore')])
            for label,rule in actions:
                key=label+('-cold' if n==32 else '')
                value,price=measure(choose,z,rule,label.removeprefix('anchor-') if '-' in label else '')
                arms[key]=dict(value,cost=total(load,fee,price))
    require(set(arms)==set(ARMS) and arms['anchor']['raw']==arms['anchor-restore']['raw'] and
            all(arms['repeat-anchor'][k]==v for k,v in arms['anchor'].items() if k!='cost'),'restore')
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=arms)


def run(name):
    data=read('buy-'+name)
    cache={}
    def build(g,k):
        if g not in cache:
            cache[g]=guide.priors(g-FIRST)
        return unit(data[g,k],cache[g])
    archive('preserve-'+name,build)


if __name__=='__main__':
    for name in sys.argv[1:]:
        run(name)
