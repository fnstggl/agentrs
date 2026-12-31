"""Read-only verification of the committed Edge episodes. No live devices or learner imports."""
from collections import Counter
from functools import lru_cache
import gzip
import hashlib
import json
from math import isfinite
from pathlib import Path
import sys
import numpy as np


ROOT = Path('work/.cache/survey/learn')
WIDTHS = (.9,1.2,1.8,2.1)
LABELS = ('live','scramble')
B = np.arange(100)
STATIONARY = np.array([[0]+[4]*12,[300]+[4]*12],np.int16)


def check(condition, what):
    if not condition:
        raise ValueError(what)


def raw(o):
    return json.dumps(o, sort_keys=True, separators=(',',':'), allow_nan=False).encode()


def digest(s):
    return hashlib.sha256(s).hexdigest()


def cost(c):
    check(set(c)=={'cpu','wall','kib'} and c['kib']>0 and all(isfinite(z) and z>=0 for z in c.values()),
          'recorded cost')


def rng(domain,g,j):
    return np.random.Generator(np.random.PCG64([domain,g,j]))


@lru_cache(None)
def walk():
    p = np.empty((576,5,25),np.int16)
    for u in range(576):
        for d,(dx,dy) in enumerate(((1,0),(0,1),(-1,0),(0,-1),(0,0))):
            y,x=divmod(u,24)
            for t in range(25):
                p[u,d,t] = 24*y+x
                x,y=(x+dx)%24,(y+dy)%24
    return p


def positions(x):
    check(x.shape==(100,32,13) and x.dtype==np.int16,'paid shape')
    check((x[:,:2]==STATIONARY).all(),'stationary')
    check((x[:,:,1:] == x[:,:,1:2]).all() and np.all((x[:,2:,1]>=0)&(x[:,2:,1]<4)),'straight')
    check(np.all((x[:,:,0]>=0)&(x[:,:,0]<576)),'launch')
    return walk()[x[:,:,0],x[:,:,1],:13]


def schedule(g,j):
    r = rng(912031,g,j)
    start = r.integers(576,size=100)
    spin = r.integers(4,size=100)
    priority = r.random((100,48))
    half = np.argsort(priority,axis=1,kind='stable')[:,:28]
    x = np.empty((100,32,13),np.int16)
    x[:,:2] = STATIONARY
    ring = walk()[start,spin]
    x[:,2:4,0] = ring[:,[0,12]]
    x[:,2:4,1:] = spin[:,None,None]
    x[:,4:,0] = ring[B[:,None],half%24]
    x[:,4:,1:] = ((spin[:,None]+np.where(half<24,1,-1))%4)[:,:,None]
    sorted_halves = np.sort(half,axis=1)
    check(np.all(np.diff(sorted_halves)>0),'sample without replacement')
    return x


@lru_cache(None)
def periodic(s):
    d = np.abs(np.arange(24)[:,None]-np.arange(24))
    d = np.minimum(d,24-d)
    kernel = np.exp(-.5*(d/s)**2)
    kernel[d>int(4*s+.5)] = 0
    return kernel/kernel[0].sum()


def meter(g,j,x,compare=False):
    """Regenerate already paid replies with independent dense circular convolution."""
    r = rng(118510,g,j)
    widths = r.integers(4,size=100)
    noise = r.standard_normal((100,24,24))
    displays = 1-2*r.integers(2,size=100)
    filt = np.empty_like(noise)
    for i,s in enumerate(WIDTHS):
        w = periodic(s)
        filt[widths==i] = w @ noise[widths==i] @ w.T
    labels = (filt>=0).reshape(100,576)
    observed = labels[B[:,None,None],positions(x)]
    y = (displays[:,None,None]*(1+np.logical_xor(observed[:,:,1:],observed[:,:,:-1]))).astype(np.int8)
    if compare:
        from survey.host import measure
        for i in B:
            env = ('edge',labels[i].reshape(24,24),int(displays[i]))
            check(y[i].tolist()==[measure(env,w) for w in x[i].tolist()],'single-record result')
    return y,np.bincount(widths,minlength=4),float(np.abs(filt).min())


def split(g,j):
    r = rng(51351,g,j)
    phase = np.where(r.integers(2,size=100),-1,1)
    cuts = r.integers(6,27,size=100)
    return phase,cuts


def labels(x,y,phase,cuts):
    """Recover all phases solely from paths and paid readings. Use first visit to censor."""
    check(y.shape==(100,32,12) and y.dtype==np.int8,'reply shape')
    check(np.all(np.sign(y)==np.sign(y[:,:1,:1])) and np.all(np.abs(y[:,:2])==1)
          and np.all(np.abs(y)<=2),'sign or calibration')
    check(np.all(np.abs(phase)==1) and np.all((6<=cuts)&(cuts<=26)),'phase and prefix')
    path = positions(x)[:,2:]
    ring = path[:,:2,:12].reshape(100,24)
    check(np.all(path[:,0,-1]==ring[:,12]) and np.all(path[:,1,-1]==ring[:,0]),'full circuit')
    changed = (np.abs(y[:,2:])==2)
    relative = np.cumsum(changed[:,:2].reshape(100,24),axis=1)
    check(np.all(relative[:,-1]%2==0),'inconsistent circuit')
    root = np.zeros((100,576),np.int8)
    root[B[:,None],ring] = phase[:,None]*(1-2*(np.roll(relative,1,axis=1)%2))
    anchor = root[B[:,None],path[:,:,0]]
    check(np.all(anchor!=0),'unknown reference')
    rel = np.cumsum(changed,axis=2)
    tags = anchor[:,:,None]*(1-2*(rel%2))
    site = path[:,:,1:]
    field = root.copy()
    field[B[:,None,None],site] = tags
    check(np.all(field[B[:,None,None],site]==tags) and np.all(field[B[:,None],ring]==root[B[:,None],ring]),
          'repeated site')
    first = np.full((100,576),30,np.int8)
    np.minimum.at(first,(B[:,None,None],path),np.arange(30,dtype=np.int8)[None,:,None])
    prefix = first < cuts[:,None]
    a,b = np.where(prefix,field,0),np.where(prefix,0,field)
    check(np.all(np.any(b,axis=1)) and not np.any(a*b),'nonempty disjoint supervision')
    # An orthogonal half-trace is new except where the opposite trace has met its end.
    origins = path[:,2:,0]
    counts = np.zeros((100,576),np.int8)
    np.add.at(counts,(B[:,None],origins),1)
    check(counts.max()<=2 and np.all(np.count_nonzero(field,axis=1)==360-(counts==2).sum(1)),
          'distinct measured sites')
    counts.fill(0)
    np.add.at(counts,(B[:,None],origins),np.arange(2,30)[None,:]<cuts[:,None])
    check(np.all(np.count_nonzero(a,axis=1)==12*cuts-(counts==2).sum(1)),'prefix sites')
    return a.reshape(100,24,24),b.reshape(100,24,24)


def paid(root,g,j):
    with np.load(root/f'paid-{g}'/f'{j}.npz',allow_pickle=False) as saved:
        check(set(saved.files)=={'a','b','info'},'stored arrays')
        a,b,stamp = saved['a'],saved['b'],saved['info'].tobytes()
    info = json.loads(stamp)
    check(raw(info)==stamp and a.dtype==b.dtype==np.int8 and a.shape==b.shape==(100,24,24),'stored layout')
    check(info['inputs']==digest(a.tobytes()) and info['future']==digest(b.tobytes()),'stored hashes')
    return a,b,info


def reconstruct(info,g,j,compare=False):
    # Replay only the already committed orders and answers of this receipt.
    x = schedule(g,j)
    check(info['orders']==digest(x.tobytes()),'orders')
    y,widths,gap = meter(g,j,x,compare)
    check(info['replies']==digest(y.tobytes()),'responses')
    phase,cuts = split(g,j)
    known,future = labels(x,y,phase,cuts)
    check(info['inputs']==digest(known.tobytes()) and info['future']==digest(future.tobytes()),
          'recomputed commitments')
    return known,future,cuts,widths,gap


def verify(root,g,j,compare,record=None):
    if record is None:
        a,b,info = paid(root,g,j)
    else:
        info = record['experience']
        check(record['block']==j,'record order')
    known,future,cuts,widths,gap = reconstruct(info,g,j,compare)
    if record is None:
        check(np.array_equal(a,known) and np.array_equal(b,future),'cached example or target')
    a,b = known,future
    bill = dict(actions=48000,orders=3200,launches=3200,resets=3200,moves=38400,replies=38400,requests=3200)
    cost(info['cost'])
    check(info['caps']==cuts.tolist() and info['price']==bill and info['count']==100
          and info['supervised']==np.count_nonzero(future),'prefixes or charges')
    n = np.count_nonzero(a,axis=(1,2))
    m = np.count_nonzero(b,axis=(1,2))
    scrambled = b[np.arange(-1,99)]
    overlap = np.count_nonzero(a*scrambled)
    actual = Counter(actions=48000,clones=100,orders=3200,replies=38400,
                     known=int(n.sum()),future=int(m.sum()),scramble_overlap=int(overlap),
                     public_differential=3200 if compare else 0,negative_phase=int((split(g,j)[0]<0).sum()))
    return info,actual,widths,gap


def records(folder,kind):
    rows = json.loads(gzip.decompress((folder/f'training-{kind}.json.gz').read_bytes()))
    check([(r['group'],r['kind']) for r in rows]==[(g,kind) for g in range(8)],'training membership')
    return rows


def audit(root=ROOT,groups=range(8),blocks=100):
    public = None
    if root is None:
        first,second = (records(Path('survey'),kind) for kind in LABELS)
        public = {}
        for g in groups:
            live,control = first[g]['records'],second[g]['records']
            check(len(live)==len(control)==100,'training block count')
            check(all(a['experience']==b['experience'] and a['block']==b['block'] for
                      a,b in zip(live,control)),'paired history')
            public[g] = live
    stats = Counter()
    details = []
    for g in groups:
        counts, fees, widths = Counter(), Counter(), np.zeros(4,int)
        stamps = []
        gap = 1.
        for j in range(blocks):
            info,t,w,margin = verify(root,g,j,j==0,public[g][j] if public is not None else None)
            stamps.append(info)
            counts.update(t)
            stats.update(t)
            widths += w
            gap = min(gap,margin)
            fees['cpu'] += info['cost']['cpu']
            fees['wall'] += info['cost']['wall']
            fees['peak_kib'] = max(fees['peak_kib'],info['cost']['kib'])
        details.append(dict(group=g,stream=digest(raw(stamps)),counts=counts,scales=widths.tolist(),
                            closest_zero=round(gap,14),fees=fees))
    return dict(totals=stats,groups=details)


if __name__=='__main__':
    src = ROOT if len(sys.argv)<2 else (None if sys.argv[1]=='public' else Path(sys.argv[1]))
    print(raw(audit(src)).decode())
