"""Value of two paid interventions. Fit paired differences without any hidden labels."""
import gzip
import json
import numpy as np
from .records import CACHE,canonical,commit_once,digest,measure,pack,path,require
from .value_practice import contents,chunks

DOSES = (100,1000,10000)
KINDS = ('two','one','shuffled','blind')


def data(h,ledger):
    xs,ys,xb,yb = [],[],[],[]
    for first in chunks():
        r = contents(h,first)
        require(digest(canonical(r['rows']))==ledger[h,first]['sha'],'changed experience')
        for v in r['rows']:
            q = {a['index']:a['q'] for a in v['branches']}
            xs.append(v['feature'])
            ys.append([q[i] for i in v['active']])
            xb.append(v['geometry'])
            yb.append([q[i] for i in v['blind']])
    require(len(xs)==10256,'device count')
    return tuple(map(np.asarray,(xs,ys,xb,yb)))


def regress(x,y):
    scale = x.std((0,1)).clip(1e-8)
    design = (x[:,1]-x[:,0])/scale
    w = np.linalg.solve(design.T@design+.01*np.eye(len(scale)),design.T@y)
    return w/scale


def fit(h,inputs,n,kind):
    blind = kind=='blind'
    x,y = inputs[2:] if blind else inputs[:2]
    j = int(kind!='one')
    target = y[:n,1,j]-y[:n,0,j]
    order = (np.random.default_rng(8100000+h).permutation(n)
             if kind=='shuffled' else np.arange(n))
    coef = regress(x[:n],target[order])
    require(np.isfinite(coef).all(),'nonfinite coefficient')
    pred = (x[10000:,1]-x[10000:,0])@coef
    index = (pred>0).astype(int)
    trial = y[10000:,:,j]
    gain = trial[:,1]-trial[:,0]
    picked = trial[np.arange(len(pred)),index]
    two = y[10000:,:,1]
    return dict(h=h,n=n,kind=kind,coef=coef.tolist(),target=j+1,
                order=digest(canonical(order.tolist())),retained=int((order==np.arange(n)).sum()),
                pred=pred.tolist(),gain=gain.tolist(),correct=int(np.sum(picked==trial.max(1))),
                ties=int((gain==0).sum()),indifferent=int((pred==0).sum()),
                q=float(picked.mean()),random=float(trial.mean()),
                q2=float(two[np.arange(len(pred)),index].mean()),random2=float(two.mean()),
                regret=float((trial.max(1)-picked).mean()),mse=float(((gain-pred)**2).mean()),
                null=float((gain**2).mean()))


def group(h,ledger):
    inputs,prep = measure(data,h,ledger)
    models = []
    for n in DOSES:
        for kind in KINDS:
            row,fee = measure(fit,h,inputs,n,kind)
            models.append(dict(row,cost=fee))
    return dict(h=h,models=models,prep=prep)


def train():
    ledger = json.loads(gzip.decompress(path('value_practice').read_bytes()))
    require([(a['h'],a['start']) for a in ledger]==[(h,i) for h in range(8) for i in chunks()],
            'membership')
    lock = digest(canonical(ledger))
    ledger = {(v['h'],v['start']):v for v in ledger}
    folder = CACHE/'value_theta'
    folder.mkdir(exist_ok=True,parents=True)
    items = []
    for h in range(8):
        p = folder/f'{h}.json.gz'
        if not p.exists():
            row = group(h,ledger)
            commit_once(p,pack(dict(row,lock=lock)))
            print(h,'value',[(v['kind'],round(v['q2']-v['random2'],6)) for v in row['models'][-4:]],flush=True)
        r = json.loads(gzip.decompress(p.read_bytes()))
        require(r['lock']==lock and r['h']==h,'checkpoint')
        items.append(r)
    commit_once(path('value_theta'),pack(items))


if __name__=='__main__':
    train()
