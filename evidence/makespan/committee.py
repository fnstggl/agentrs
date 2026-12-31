"""Propose public orders by dispersion of profiled terminal prices."""
from collections import Counter
import numpy as np
from work.route import digest,canonical,require
from .design import starters
from .search import DELAY,exchange,canonical_groups,values,profile


def menu(n):
    rng = np.random.default_rng(412807+n)
    words = rng.integers(192,size=(128,10)).tolist()
    for _ in range(128):
        jobs = rng.choice(24,5,replace=False)
        words.append((8*rng.choice(jobs,10)+rng.integers(8,size=10)).tolist())
    return words


def constrained(counts,y):
    x = np.array(counts,float)
    t = np.array(y)*(-1 if y[0]<0 else 1)
    z = x-x.mean()
    v = (z@(t-t.mean()))/(z@z)
    candidates = [(t.mean()-v*x.mean(),v)]
    for a in (10,18):
        candidates.append((a,float(np.clip((x@(t-a))/(x@x),1,1.25))))
    for b in (1,1.25):
        candidates.append((float(np.clip((t-b*x).mean(),10,18)),b))
    return min((float(np.sum((t-a-b*x)**2)),float(a),float(b))
               for a,b in candidates if 10<=a<=18 and 1<=b<=1.25)


def static_values(words):
    def cost(w,bit):
        lanes = [0,0]
        for t in w:
            lanes[(t//8>>bit)&1 if bit>=0 else 0] += 2*(t%8+1)
        return max(lanes)
    return np.asarray([[cost(w,bit) for w in words] for bit in range(-1,5)])


def decide(x,y,kind):
    options = menu(len(x))
    codes,results,errors,cost = exchange(x,y,kind,16,1024,1)
    selected = {}
    for i in np.argsort(errors[:,-1],kind='stable'):
        key = tuple(map(tuple,canonical_groups(codes[i,-1])))
        selected.setdefault(key,int(i))
    models = list(selected)
    entries = list(selected.values())
    counts = results[entries,-1]
    require(np.array_equal(values(x,kind,models),counts),'training')
    n = len(models)
    stats = static_values(x+options)
    a,b,loss = profile(np.vstack((counts,stats[:,:len(x)])),y)
    temp = max(4.,float(np.median(loss[:n]-loss[:n].min())))
    val = np.vstack((values(options,kind,models),stats[:,len(x):]))
    pred = a[:,None]+b[:,None]*val
    keep = {}
    for i in np.argsort(loss,kind='stable'):
        keep.setdefault(tuple(pred[i]),int(i))
    voters = list(keep.values())
    weight = np.exp(-(loss[voters]-loss.min())/temp)
    weight /= weight.sum()
    selected_pred = pred[voters]
    mean = weight@selected_pred
    variance = weight@np.square(selected_pred-mean)
    uses = np.bincount([t//8 for row in x for t in row],minlength=24)
    bonus = .1*np.mean(1/(1+uses[np.asarray(options)//8]),axis=1)
    score = variance+bonus
    j,h = np.argsort(-score,kind='stable')[:2]
    return options[j],dict(n=len(x),law=kind,menu=digest(canonical(options)),count=len(options),
             choose=int(j),score=float(score[j]),second=int(h),gap=float(score[j]-score[h]),
             unique=n,candidates=models,entries=entries,loss=loss.tolist(),temp=temp,
             head=np.stack((a,b),axis=1).tolist(),voters=voters,weight=weight.tolist(),
             prediction=pred[:,j].tolist(),alternative=pred[:,h].tolist(),
             forecasts=digest(pred.tobytes()),work=cost)


def probe(ask):
    x,y,events = [],[],[]
    work = Counter()
    def take(w,ev):
        events.append(ev)
        y.append(ask(w))
        x.append(w)
    for w in starters():
        take(w,dict(initial=True))
    choice = [constrained([0,16,r],y) for r in (160,88)]
    kind = DELAY[int(choice[1][0]<choice[0][0])]
    while len(x)<32:
        q,ev = decide(x,y,kind)
        work.update({k:v for k,v in ev['work'].items() if type(v) is int and k!='seed'})
        work['proposals_scored']+=ev['count']
        work['forecasts']+=(ev['unique']+6)*ev['count']
        work['control_fits']+=6
        take(q,ev)
    return dict(x=x,y=y,events=events,work=dict(**work,probes=32,law=kind,selection=choice))
