"""Non-panel device examples. Only x and y are used in inference."""
import numpy as np
if __package__:
    from . import rival
else:
    import rival
from time import process_time


def features(x,p):
    X = np.where(x[:,:,None]==0,0,2*((x[:,:,None]-1)>>np.arange(12)&1)-1)
    out = []
    for mode,lag,w in p:
        z = X@w
        old = np.zeros_like(z)
        if lag:
            old[:,lag:] = z[:,:-lag]
        out.append([z*z,z*z+old*old,(z-old)**2,(z+old)**2][mode])
    return np.stack((np.ones_like(z),*out),axis=-1).reshape(-1,3)


def draw(seed,tape,mode):
    rng = np.random.default_rng(seed)
    weights = rng.integers(-8,9,(2,12)).tolist()
    d,e = rng.choice(np.arange(1,5),2,replace=False).tolist()
    if mode<0:
        weights = [[4]*12,[4,-4]*6]
    gains = rng.uniform(.65,1.35,2)
    coef = np.array([rng.uniform(-240,240),*gains])*(2*rng.integers(2)-1)
    if mode<0:
        coef *= (1 if mode==-1 else -1)*np.sign(coef[1])
    p = [[2, d,weights[0]],[3,e,weights[1]]] if mode==2 else [
         [int(mode==1),j if mode==1 else 0,w] for j,w in zip([d,e],weights)]
    x = rng.integers(1,4097,(32,8))
    if tape=='isolated':
        x[:,1:] = 0
    elif tape=='gaps':
        x[:,[1,4,5]] = 0
    x[:2]=0
    x[1,-1]=4096
    y = (features(x,p)@coef).reshape(x.shape)+rng.normal(0,160,x.shape)
    u = rng.integers(1,4097,(128,16))
    for j in range(1,16):
        z = rng.random(64)
        u[64:,j] = np.where(z<.4,u[64:,j-1],np.where(z<.7,4097-u[64:,j-1],u[64:,j]))
    return p,x,y,u,features(u,p)@coef


def score(v,x,y,g,t):
    head = np.linalg.lstsq(features(x,v),y.ravel(),rcond=None)[0]
    err = np.abs(features(g,v)@head-t)
    return float((err<=160).mean()),float(err.mean())


def check(result):
    assert set(result)=={'peak','distilled','work'}
    for name in ('peak','distilled'):
        p = result[name]
        assert len(p)==2 and [a[0] for a in p] in ([0,0],[1,1],[2,3])
        for m,j,w in p:
            assert (j in range(1,5) if m else j==0)
            assert len(w)==12 and all(type(v) is int and -8<=v<=8 for v in w)
        assert p[0][0]==0 or p[0][1]!=p[1][1]
    q = result['work']
    assert q['proposals']==17*q['sites']==17*24*q['sweeps']
    assert q['projections']+q['degenerate']==q['judged']


def evaluation():
    from collections import Counter
    from hashlib import sha256
    import json
    import resource
    import sys
    modes = {-1:'Keep',-2:'Invert',0:'Rebind',1:'Window',2:'Motion'}
    rows = []
    summaries = {}
    total = Counter()
    floors = []
    for h in range(6):
        for style in ('dense','isolated','gaps'):
            twins = {}
            forecasts = {}
            for mode,law in modes.items():
                if style!='dense' and mode<=0:
                    continue
                p,x,y,u,truth = draw(841120+h,style,mode)
                twins[mode] = x,y,truth
                for n in (16,32):
                    t = process_time()
                    result = rival.solve_both(x[:n].tolist(),y[:n].tolist())
                    seconds = process_time()-t
                    check(result)
                    work = result['work']
                    total.update({k:v for k,v in work.items() if type(v) is int})
                    methods = [result['peak'],result['distilled'],p]
                    scores = [score(w,x[:n],y[:n],u,truth)[0] for w in methods]
                    forecasts[mode,n] = methods[:2]
                    rows.append([h,style,law,n,scores,methods[:2],seconds,work])
                    summaries.setdefault(f'{style}/{law}/{n}',[]).append([*scores,seconds])
            if style=='isolated':
                x,a,v = twins[1]
                other,b,w = twins[2]
                assert np.array_equal(x,other) and np.array_equal(a,b)
                for n in (16,32):
                    assert forecasts[1,n]==forecasts[2,n]
                floors.append(int(np.count_nonzero(np.abs(w-v)>320)))
            if '--progress' in sys.argv:
                print(h,style,flush=True,file=sys.stderr)
    def encode(v):
        return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False)
    ordered = [[h,style,law,n,scores,p,work] for h,style,law,n,scores,p,_,work in rows]
    quality = {key:np.mean(v,axis=0).tolist() for key,v in summaries.items()}
    out = dict(rows=len(rows),columns=['peak','distilled','true_features','cpu_s'],means=quality,
               minimum_pair_misses=floors,rate_upper=1-sum(floors)/(4096*len(floors)),
               work=dict(total),max_cpu=max(row[-2] for row in rows),
               total_cpu=sum(row[-2] for row in rows),
               peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               static_hits=sum(row[2] in ('Keep','Invert') and row[-1]['static_control']
                               for row in rows),outcomes=sha256(encode(ordered).encode()).hexdigest())
    print(encode(out))


if __name__=='__main__':
    evaluation()
