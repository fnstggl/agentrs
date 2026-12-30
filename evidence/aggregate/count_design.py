"""Open-loop four-press masks. No observed outcomes or assignments."""
from itertools import permutations
from random import Random
import numpy as np

TRIPLES = np.asarray(list(permutations(range(12),3)),dtype=np.int16)
ALL = 4095
MODES = ("plain","select","store")


def features(mode,questions):
    x = np.asarray(questions,dtype=np.int64)
    if x.ndim!=2 or not np.all((x>=0)&(x<=ALL)):
        raise ValueError("masks")
    A,B,C = TRIPLES.T
    last = (x[:,-1,None]>>np.arange(12))&1
    if mode=="plain":
        return last[:,A].astype(np.uint8)
    a,b,c = (last[:,i].astype(np.uint8) for i in (A,B,C))
    if mode=="select":
        return np.where(b,a,c)
    if mode!="store":
        raise ValueError("mode")
    # Which complete mask was present at the last time channel b was set?
    latest = np.zeros_like(last)
    for mask in x.T:
        latest = np.where((mask[:,None]>>np.arange(12))&1,mask[:,None],latest)
    return c & ((latest[:,B]>>A)&1).astype(np.uint8)


def pool(seed,size):
    r = Random(seed)
    bank = []
    for j in range(size):
        history = [r.randrange(4096) for _ in range(3)]
        if j%4==0:
            history[2] |= r.randrange(4096)
        if j%4==1:
            history[1] = ALL
        final = r.randrange(1,4095)
        bank.append((*history,final))
    return bank


def paired(n=30):
    """Balanced 12-column contrasts and their complements, then rotated channels."""
    masks = []
    residues = {j*j%11 for j in range(1,11)}
    for shift in (0,1):
        block = [(1+sum(1<<(j+1) for j in range(11) if (j-i)%11 in residues))
                 for i in range(11)]
        block = [((v<<shift)|(v>>(12-shift)))&ALL for v in block]
        masks += block+[ALL^v for v in block]
    return [(*q[:3],v) for q,v in zip(pool(38190,n),masks[:n],strict=True)]


def design(mode="blind",n=30,size=1536,seed=7251):
    """n public probes *after* the two mandatory coding runs.

    With blind no target information is available. In each included model
    maximize the squared length remaining after projection on previous rows.
    Combine by the product, giving the same weight to each log determinant.
    """
    if mode not in (*MODES,"blind") or not 1<=n<=30 or size<n:
        raise ValueError("mode or size")
    bank = pool(seed,size)
    allowed = MODES if mode=="blind" else (mode,)
    rows,norms,basis = {},{},{}
    for name in allowed:
        F = features(name,bank).astype(np.float64)
        F -= F.mean(axis=1,keepdims=True)
        rows[name] = F
        norms[name] = np.einsum("ij,ij->i",F,F)
        basis[name] = []
    picks = []
    for j in range(n):
        current = [k for k in allowed if k!="plain" or j<11]
        gain = np.ones(size)
        for k in current:
            gain *= norms[k]/len(TRIPLES)
        gain[picks] = -1
        i = int(np.argmax(np.round(gain,12)))
        picks.append(i)
        for k in current:
            v = rows[k][i].copy()
            for old in basis[k]:
                v -= np.dot(v,old)*old
            mag = np.linalg.norm(v)
            if mag<1e-7:
                raise ValueError("rank")
            v /= mag
            basis[k].append(v)
            norms[k] = np.maximum(0,norms[k]-(rows[k]@v)**2)
    return [bank[i] for i in picks]
