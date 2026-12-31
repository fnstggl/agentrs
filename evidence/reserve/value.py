"""Counterfactual practice from smaller paid workshops. No installation scores."""
import gzip
import sys
from random import Random
import json
import numpy as np
from .practice import schedule,CROSS
from .host import evaluate
from .inquiry import INITIAL,menu,probabilities,fit,values
from .propose import recover
from .port import prices
from .records import CACHE,read,commit_once,path,canonical,digest,measure,pack,require


def experience(h,i,weights):
    seed = 9400000+10000*h+i
    r = Random(seed)
    jobs,law,sign = r.sample(CROSS,14),r.choice(('reserve','fill')),r.getrandbits(1)
    stock = schedule(seed)
    n = Random(seed+2000000).randint(3,15)
    x = stock[:n]
    x[2] = INITIAL.copy()
    ask = lambda word:evaluate((law,jobs,sign),word)
    y = list(map(ask,x))
    follow = stock[min(n+1,15)]
    offers,design,p = menu(x,y,14,weights)
    # Every order is fixed before its own display, including the common follow-up.
    receipt = digest(canonical([x,y,offers,follow]))
    answers = [[ask(w),ask(follow)] for w in offers]
    trials = stock[16:]
    test = [evaluate(('fill',jobs,sign),w) for w in trials]
    pairs = np.array(trials)[:,[0,2]].T-1
    refused = 1-(np.array(test)[:,3]^y[0][0])
    def utility(q):
        return float(np.mean((q[pairs[0],pairs[1]]-refused)**2))
    stop = utility(p)
    benefit = []
    for w,(a,b) in zip(offers,answers,strict=True):
        one = utility(probabilities(x+[w],y+[a],14,weights))
        two = utility(probabilities(x+[w,follow],y+[a,b],14,weights))
        benefit.append([stop-one,stop-two])
    trace = [x,y,offers,answers,follow,trials,test]
    return dict(n=n,receipt=receipt,paid=digest(canonical(trace)),features=digest(design.tobytes()),
                forecast=digest(p.tobytes()),stop=stop,benefit=benefit,
                shared=prices(n+32),separate=prices(9*n+160)),design,trace


def batch(h):
    out = []
    (weights,sha),setup = measure(recover,h,'real',12)
    root = CACHE/'value'/str(h)
    root.mkdir(parents=True,exist_ok=True)
    for i in range(564):
        target = root/f'{i}.json'
        if not target.exists():
            (summary,design,trace),cost = measure(experience,h,i,weights)
            commit_once(target,canonical(dict(h=h,i=i,summary=summary,design=design.tolist(),
                                               trace=trace,cost=cost)))
        item = json.loads(target.read_bytes())
        a = item['summary']
        require((item['h'],item['i'])==(h,i) and digest(canonical(item['trace']))==a['paid']
                and digest(np.array(item['design']).tobytes())==a['features'],'practice')
        out.append(dict(a,i=i,part='train' if i<500 else 'validate',cost=item['cost']))
    dest = path('value-practice-'+str(h))
    if not dest.exists():
        commit_once(dest,pack(dict(h=h,prior=sha,setup=setup,data=out)))
    print('paired',h,flush=True)


def sample(h):
    panel = json.loads(gzip.decompress(path('value-practice-'+str(h)).read_bytes()))
    root = CACHE/'value'/str(h)
    features = []
    for i,r in enumerate(panel['data']):
        a = np.array(json.loads((root/f'{i}.json').read_bytes())['design'])
        require(digest(a.tobytes())==r['features'] and i==r['i'],'features')
        features.append(a)
    return np.array(features),np.array([v['benefit'] for v in panel['data']]),np.array(
        [v['n'] for v in panel['data']]),np.array([v['stop'] for v in panel['data']])


def regression(h,features,benefit,n):
    require(len(features)==len(benefit)==len(n)==500,'training only')
    shuf = np.random.default_rng(9236001+h).permuted(benefit[:,:,1],axis=1)
    target = np.concatenate([benefit,shuf[:,:,None]],axis=2)
    beta = fit(features,target)
    blind = np.stack([benefit[ix,:4,1].mean(0) for ix in (n<10,n>=10)])
    return dict(h=h,beta=beta.tolist(),blind=blind.tolist(),shuffle=digest(shuf.tobytes()))


def load(h):
    data = json.loads(gzip.decompress(path('prices-learned').read_bytes()))[h]
    require(data['h']==h and digest(canonical(data['weights']))==data['sha'],'buyer lock')
    return dict(beta=np.array(data['weights']['beta']),blind=np.array(data['weights']['blind']),
                sha=data['sha'])


def train():
    rows = []
    for h in range(8):
        data,setup = measure(sample,h)
        result,cost = measure(regression,h,*(v[:500] for v in data[:3]))
        rows.append(dict(h=h,sha=digest(canonical(result)),weights=result,cost=cost,setup=setup))
    if not path('prices-learned').exists():
        commit_once(path('prices-learned'),pack(rows))
    else:
        for r in rows:
            require(load(r['h'])['sha']==r['sha'],'changed fit')


def validate(h):
    theta = load(h)
    data = sample(h)
    rows = []
    for i in range(500,564):
        x,y,n,z = (q[i] for q in data)
        score = values(x,n,theta)
        picked = {k:int(np.argmax(v)) for k,v in score.items()}
        rows.append(dict(h=h,i=i,n=int(n),score=score,choice=picked,stop=float(z),
                         earned={k:y[j].tolist() for k,j in picked.items()},
                         upper=y.max(0).tolist(),average=y.mean(0).tolist()))
    return dict(h=h,sha=theta['sha'],rows=rows)


def check():
    panels = []
    for h in range(8):
        s,fee = measure(validate,h)
        panels.append(dict(s,cost=fee))
    if not path('prices-validation').exists():
        commit_once(path('prices-validation'),pack(panels))
    else:
        saved = json.loads(gzip.decompress(path('prices-validation').read_bytes()))
        for a,b in zip(panels,saved,strict=True):
            require(canonical(a['rows'])==canonical(b['rows']),'changed validation')


if __name__=='__main__':
    if sys.argv[1]=='fit':
        train()
    elif sys.argv[1]=='check':
        check()
    else:
        for h in range(*map(int,sys.argv[1:3])):
            batch(h)
