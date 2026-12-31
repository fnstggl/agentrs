"""Meter paired intervention rollouts. Only the separate simulator sees exceptions."""
import gzip
import json
from random import Random
import sys
import numpy as np
from .records import CACHE,ROOT,digest,canonical,measure,pack,commit_once,path,require
from .network import load
from .train import ready
from .interface import invert,prices,history
from .practice import schedule
from .value_features import propose,menu,latent,features,frequencies,score

COUNT = 10256
CHUNK = 64


def predictor(h):
    state = json.loads(gzip.decompress(path('smoothed').read_bytes()))[h]['models'][0]
    require(state['variant']=='exceptions' and state['h']==h,'fixed acquisition prior')
    require(state['sha']==digest(canonical(state['theta'])),'weights')
    return load(state['theta']),state['sha']


def clone(seed):
    r = Random(seed)
    rank = [0]+r.sample(range(1,13),12)
    mode = r.getrandbits(1)
    f,m,sign = r.choice((3,8,15)),r.choice((3,8,15)),r.getrandbits(1)
    flip = Random(seed+800000)
    rate = flip.choice((0,.08,.16,.24))
    win = [[rank[a]>rank[b] for b in range(13)] for a in range(13)]
    for a in range(1,13):
        for b in range(a+1,13):
            if flip.random()<rate:
                win[a][b],win[b][a] = win[b][a],win[a][b]
    u = Random(seed+400000)
    noise = [[u.random() for _ in range(8)] for _ in range(28)]
    def ask(index,w):
        previous = leader = w[0]
        bits = []
        for c,z in zip(w[1:],noise[index],strict=True):
            take = c!=leader and (win[c][leader] or (mode and win[c][previous]))
            p = 100-m if take else f
            bits.append(int(z<(100-p if sign else p)/100))
            if take:
                leader = c
            previous = c
        return bits
    return ask


def prepare(h,i):
    seed = 7100000+20000*h+i
    r = Random(seed+600000)
    n = r.choice((2,4,8,12,14))
    x = schedule(seed+200000)[:n]
    ask = clone(seed)
    y = [ask(j,w) for j,w in enumerate(x)]
    history(x,y,n)
    menu_seed = r.getrandbits(64)
    pair = r.sample(range(6),2)
    more = r.sample(range(1,13),9)
    tests = []
    for j in range(12):
        choices = range(1,13) if j<6 else r.sample(range(1,13),6)
        tests.append([r.choice(choices) for _ in range(9)])
    return dict(i=i,x=x,y=y,n=n,menu=menu_seed,pair=pair,more=more,tests=tests),ask


def rollout(h,first,net):
    items,ports = zip(*(prepare(h,i) for i in range(first,min(first+CHUNK,COUNT))))
    b = len(items)
    n = np.array([t['n'] for t in items])
    sign = np.array([invert(t['y']) for t in items])
    x = np.zeros((b,16,9),np.int32)
    y = np.zeros((b,16,8),np.int32)
    for i,t in enumerate(items):
        x[i,:n[i]] = t['x']
        y[i,:n[i]] = t['y']
    visits = frequencies(x,n,13)
    prior = latent(net,x,y,n,13)
    candidates,blind = [],[]
    for i,t in enumerate(items):
        a = propose(t['menu'],13)
        candidates.append(menu(a,prior[2][i],visits[i]))
        blind.append(menu(a,None,visits[i],True))
    # Training an observation-free investigator requires its actual arm costs
    # when its ascending order differs. Keep the same two sampled menu indices.
    ids = np.array([t['pair'] for t in items])
    ix = np.arange(b)[:,None]
    active = np.asarray(candidates)[ix,ids]
    passive = np.asarray(blind)[ix,ids]
    f,forecasts = features(active,visits,n,prior)
    blind_f,_ = features(passive,visits,n)
    # Two primary branches plus a third only if blind needs an alternative.
    owners = list(np.repeat(np.arange(b),2))
    chosen = active.reshape(-1,9).tolist()
    blind_ids = np.arange(2*b).reshape(b,2)
    for i,j in zip(*np.nonzero((active!=passive).any(2))):
        blind_ids[i,j] = len(owners)
        owners.append(int(i))
        chosen.append(passive[i,j].tolist())
    x1,y1,n1 = x[owners],y[owners],n[owners]
    j = np.arange(len(owners))
    x1[j,n1] = chosen
    y1[j,n1] = [ports[i](n[i],w) for i,w in zip(owners,chosen)]
    one = latent(net,x1,y1,n1+1,13)
    following = [sorted(items[i]['more'],key=one[2][k].__getitem__) for k,i in enumerate(owners)]
    x1[j,n1+1] = following
    y1[j,n1+1] = [ports[i](n[i]+1,w) for i,w in zip(owners,following)]
    two = latent(net,x1,y1,n1+2,13)
    tests = np.asarray([t['tests'] for t in items])
    labels = np.array([[p(t['n']+2+j,w) for j,w in enumerate(t['tests'])]
                       for p,t in zip(ports,items)])
    base = score(prior,tests,labels,sign)
    after = [score(v,tests[owners],labels[owners],sign[owners]) for v in (one,two)]
    lines = []
    for i,t in enumerate(items):
        pair = [2*i,2*i+1]
        other = blind_ids[i].tolist()
        branches = []
        for a in sorted(set(pair+other)):
            xx,yy = x1[a,:n[i]+2].tolist(),y1[a,:n[i]+2].tolist()
            history(xx+t['tests'],yy+labels[i].tolist(),int(n[i])+14)
            branches.append(dict(index=int(a),x=xx[-2:],y=yy[-2:],q=[float(v[a]) for v in after]))
        lines.append(dict(t,base=float(base[i]),out=labels[i].tolist(),branches=branches,
                          active=pair,blind=other,feature=f[i].tolist(),forecast=forecasts[i].tolist(),
                          geometry=blind_f[i].tolist(),prices=prices((int(n[i])+14)*len(branches))))
    return lines


def chunks():
    return range(0,COUNT,CHUNK)


def unit(h,i):
    return CACHE/'value'/str(h)/f'{i}.json.gz'


def generate(h,limit):
    net,sha = predictor(h)
    unit(h,0).parent.mkdir(exist_ok=True,parents=True)
    for first in chunks():
        if limit and first>=limit:
            break
        target = unit(h,first)
        if not target.exists():
            rows,cost = measure(rollout,h,first,net)
            commit_once(target,pack(dict(h=h,start=first,weights=sha,rows=rows,cost=cost)))
            if first%1280==0:
                print(h,first,cost,flush=True)


def contents(h,first):
    data = json.loads(gzip.decompress(unit(h,first).read_bytes()))
    require((data['h'],data['start'])==(h,first),'chunk')
    require([t['i'] for t in data['rows']]==list(range(first,min(first+CHUNK,COUNT))),'coverage')
    return data


def collect():
    out = []
    for h in range(8):
        _,sha = predictor(h)
        for first in chunks():
            rec = contents(h,first)
            require(rec['weights']==sha,'prior')
            rows = rec['rows']
            words = sum(t['prices']['resets'] for t in rows)
            out.append(dict(h=h,start=first,theta=sha,episodes=len(rows),cost=rec['cost'],
                            branches=sum(len(t['branches']) for t in rows),prices=prices(words),
                            sha=digest(canonical(rows))))
    commit_once(path('value_practice'),pack(out))


if __name__=='__main__':
    ready()
    if len(sys.argv)==1:
        collect()
    for h in sys.argv[1:]:
        generate(int(h),0)
