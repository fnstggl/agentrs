"""Disagreement among tempered balanced fits with a small count-based bonus."""
from collections import Counter
import numpy as np
from .design import starters
from .search import exchange,values,canonical_groups,profile,static
from work.route import digest,canonical,require


def menu(n):
    rng = np.random.default_rng(544203+n)
    words = rng.integers(0,576,size=(128,10)).tolist()
    for _ in range(128):
        catalog = rng.choice(36,5,replace=False)
        words.append((16*rng.choice(catalog,10)+rng.integers(16,size=10)).tolist())
    return words


def preference(x,y):
    stat = static(x[:4],y[:4])[2]
    err = profile(np.array([[0,9,90,14],[0,9,108,8]]),y[:4])[2]
    loss = [float(min(stat)),*map(float,err)]
    return ('constant','Delta','Trend')[int(np.argmin(loss))],loss


def decide(x,y,kind):
    options = menu(len(x))
    groups,answers,error,cost = exchange(x,y,kind,20,1536,1)
    selected = {}
    for j in np.argsort(error[:,-1],kind='stable'):
        key = tuple(canonical_groups(groups[j,-1]))
        selected.setdefault(key,int(j))
    models = [list(q) for q in selected]
    entries = list(selected.values())
    counts = answers[entries,-1]
    require(np.array_equal(counts,values(x,kind,models)),'prefix fit')
    a,b,loss = profile(counts,y)
    gap = loss-loss.min()
    temp = max(4.,float(np.median(gap)))
    weight = np.exp(-gap/temp)
    weight /= weight.sum()
    predicted = a[:,None]+b[:,None]*values(options,kind,models)
    mean = weight@predicted
    variance = weight@np.square(predicted-mean)
    uses = np.bincount([t//16 for row in x for t in row],minlength=36)
    bonus = .1*np.mean(1/(1+uses[np.asarray(options)//16]),axis=1)
    score = variance+bonus
    j,h = np.argsort(-score,kind='stable')[:2]
    return options[j],dict(n=len(x),law=kind,menu=digest(canonical(options)),count=len(options),
            choose=int(j),score=float(score[j]),second=int(h),gap=float(score[j]-score[h]),
            unique=len(models),candidates=models,entries=entries,loss=loss.tolist(),temp=temp,
            prediction=predicted[:,j].tolist(),alternative=predicted[:,h].tolist(),
            forecasts=digest(predicted.tobytes()),work=cost)


def probe(ask):
    x,y,events = [],[],[]
    work = Counter()
    def take(w,ev):
        events.append(ev)
        y.append(ask(w))
        x.append(w)
    for w in starters():
        take(w,dict(initial=True))
    kind,selection = preference(x,y)
    while len(x)<32:
        if kind=='constant':
            q = [(len(x)-4)%16]*10
            log = dict(n=len(x),law=kind,fixed=True)
        else:
            q,log = decide(x,y,kind)
            work.update({k:v for k,v in log['work'].items() if type(v) is int and k!='seed'})
            work['proposals_scored']+=log['count']
            work['forecasts']+=log['unique']*log['count']
        take(q,log)
    return dict(x=x,y=y,events=events,work=dict(**work,probes=32,law=kind,selection=selection))
