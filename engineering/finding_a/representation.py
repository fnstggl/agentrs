"""Positive and severed-link controls on the same equations with a shared hidden input subspace."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import science as sci
from finding_a.alt import stack

COUNTS = (0, 32, 128, 512, 2048, 8192)
N = (0, 4, 8, 16, 24, 32, 48, 64)
D, R = 64, 8

def fixed_world(seed, family):
    """science.world conditional on dimension R, via rejection on the first draw."""
    for k in range(512):
        s = [*seed, k]
        if np.random.default_rng(s).integers(4, 12) == R:
            return sci.world(s, family)
    raise ValueError('bad dimension seed')

def moment(x, y):
    """Unbiased across two disjoint sample covariance estimates for fixed task."""
    xx = x.reshape(2, -1, D)
    yy = y.reshape(2, -1)
    u, v = np.einsum('ind,in->id', xx, yy - yy.mean(1, keepdims=True))/(yy.shape[1]-1)
    m = np.outer(u, v)
    return (m + m.T)*.5

def embed(raw, seed, rotate):
    distractors = np.random.default_rng(seed).normal(size=(len(raw), D-R))
    return np.column_stack((raw, distractors)) @ rotate

def train(namespace, seed, rot, counts=COUNTS):
    # Target rank is supplied. Orientation, functions and labels are hidden.
    m = np.zeros((2, D, D))
    for i in range(max(counts)):
        ids = [namespace, seed, 0, i]
        x, y = fixed_world(ids, sci.PRACTICE[i%3])
        z = embed(x[:32], [namespace, seed, 1, i], rot)
        m[i%2] += moment(z, y[:32])
        if i+1 in counts:
            # Trust the shared representation when disjoint halves recover the same span.
            a,b = np.linalg.eigh(m)[1][:,:, -R:]
            excess = (np.sum((a.T@b)**2)/R - R/D)/(1-R/D)
            trust = np.sqrt(np.clip(excess, 0., 1.))
            yield i+1, (np.linalg.eigh(m.sum(0))[1][:, -R:], float(trust))

def likelihood_predictions(x, n, y):
    """Fixed mixture used equally on all representations. No target-family input."""
    if n == 0:
        return np.zeros(16)
    return stack.predict({}, x, np.zeros(len(x)), np.arange(n), y, 'bayes')[-16:]

def report(namespace, seed, ntask, counts=COUNTS, ns=N):
    rng = np.random.default_rng([namespace, seed, 2])
    rot = np.linalg.qr(rng.normal(size=(D, D)))[0]
    fits = dict(train(namespace, seed, rot, counts))
    learned = {k:v for k,(v,_) in fits.items()}
    trust = {str(k):t for k,(_,t) in fits.items()}
    direct = np.eye(D)
    random = direct[:, :R]
    oracle = rot[:R].T
    maps = {'raw':direct, 'random':random, 'true':oracle,
            **{str(t):v for t,v in learned.items()}}
    align = {k:float(np.sum((oracle.T@v)**2)/R) for k,v in maps.items() if k!='raw'}
    rows = {}
    for f,family in enumerate(('switch','wave')):
        result = {k:[] for k in list(maps)+['broken','zero']}
        for k in trust:
            result['blend'+k] = []
        for j in range(ntask):
            x,y = fixed_world([namespace, seed, 3, f, j], family)
            noise = [namespace, seed, 4, f, j]
            z = embed(x, noise, rot)
            wrong = np.linalg.qr(rng.normal(size=(D,D)))[0]
            preds = {}
            for k,v in {**maps,'broken':wrong @ learned[max(counts)]}.items():
                visible = z @ v
                preds[k] = np.array([likelihood_predictions(visible,n,y[:n]) for n in ns])
            for k,t in trust.items():
                preds['blend'+k] = t*preds[k] + (1-t)*preds['raw']
            for k,pred in preds.items():
                result[k].append(np.mean((pred-y[-16:])**2, axis=1).tolist())
            result['zero'].append([float(np.mean(y[-16:]**2))]*len(ns))
        rows[family] = {k:np.mean(v, axis=0).tolist() for k,v in result.items()}
    return {'overlap':align,'trust':trust,'errors':rows}

if __name__ == '__main__':
    r = report(113513, 2, 48)
    print(r['overlap'])
    for f,v in r['errors'].items():
        for a,e in v.items():
            print(f,a,np.round(e,4))
