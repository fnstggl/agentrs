"""Unlabelled design geometry for compressed disagreement scores."""
from functools import lru_cache
import numpy as np
from lab.graph import check
from lab.pair_path import construct
from .features import LINKS,GROUP


@lru_cache(None)
def gram(length=10):
    # Every interaction is a product of two distinct Bernoulli(1/2)
    # assignments. With one shared bit covariance is 1/16. With two it
    # is 3/16. Subtracting two independent schedules doubles covariance.
    events=[[frozenset(((t-d,i),(t,j))) for t in range(d,length)] for i,j,d in LINKS]
    matrix=np.array([[sum((0,1,3)[len(a&b)] for a in u for b in v) for v in events] for u in events])/8.
    check(np.linalg.eigvalsh(matrix).min()>0)
    matrix.setflags(write=False)
    return matrix


def path(heads,mode='rolling'):
    check(len(heads)==3 and mode in ('rolling','final','single'))
    n=6 if mode=='single' else 3
    return construct(heads if mode=='rolling' else [heads[-1]]*n,gram(),GROUP,mode!='single')


def dense(history):
    out=np.zeros(len(LINKS))
    out[history['terms']]=history['weights']
    return out


def intervene(spec):
    # Loss of squared score on removing each edge while other bindings
    # remain fixed. Refit only the polarity bit after every intervention.
    w=np.asarray(spec['edges'])
    viable=np.flatnonzero(w)
    check(len(viable)>=2)
    effect=np.diag(gram())[viable]*(w[viable]/spec['base'])**2
    idx=viable[np.argsort(-effect,kind='stable')]
    i,j=map(int,(idx[0],idx[-1]))
    def remove(q):
        terms=w.copy()
        terms[q]=0
        return dict(spec,edges=terms.tolist())
    cut=remove(i)
    sham=remove(j)
    restore=dict(cut,edges=cut['edges'].copy())
    restore['edges'][i]=int(w[i])
    check(spec==restore)
    return cut,sham,restore,dict(target=i,small=j,importance=effect.tolist())
