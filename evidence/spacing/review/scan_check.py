"""Reproducible 40-case port replay and least-squares comparison."""
from collections import Counter
from hashlib import sha256
import json
import numpy as np
from spacing import host
if __package__:
    from . import instrument as inst, certificate
else:
    import instrument as inst
    import certificate


def digest(data):
    return sha256(json.dumps(data,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def rate(matrix,replies,targets,truth):
    x = np.asarray(matrix,dtype=np.float64)
    y = np.asarray(replies,dtype=np.float64)
    coeff,_,rank,_ = np.linalg.lstsq(x,np.abs(y),rcond=None)
    raw = np.maximum(0,np.array(targets)@coeff)
    half = np.floor(raw)+.5
    stable = np.where(np.abs(raw-half)<=1.e-9,half,raw)
    z = np.floor(stable+.5).astype(int)*(1 if y.sum()>=0 else -1)
    errors = np.abs(z-truth)
    return dict(hits=int(np.sum(errors<=1)),exact=int(np.sum(errors==0)),absolute=int(errors.sum()),
                worst=int(errors.max()),rank=int(rank),prediction=digest(z.tolist()))


def connected(spec):
    kind,types,_,_ = spec
    if kind not in ('Touch','Fuse'):
        return []
    return [[a%3==b//3 for a in types] for b in types]


def trial(key,kind):
    original = host.font(key,kind)
    ask = host.port(original)
    bought = []
    def meter(x):
        bought.append(x.copy())
        return ask(x)
    chosen,tape = inst.run(meter)
    words,answers = tape['x'],tape['y']
    inst.require(len(words)==len(bought)==len(answers)==32 and words==bought)
    inst.require(words[:2]==[[0],[1]] and all(type(t) is int and 0<=t<36 for w in words for t in w))
    inst.require(all(1<=len(w)<=16 for w in words))
    stop = 32-tape['calibration']['remaining']
    inst.require(stop<=29 and chosen[0]==kind and chosen[3]==original[3])
    inst.require(connected(chosen)==connected(original))
    dim = 2 if kind in ('Keep','Flip') else 3
    inst.require(chosen[2][:dim]==original[2][:dim])

    # Evaluation starts only after all decisions and purchases are fixed.
    q = host.goals(key)
    paid,targets = [[inst.counts(chosen,w) for w in batch] for batch in (words,q)]
    truth = [host.detail(original,w)[1] for w in q]
    for z,w,m in zip(answers+truth,words+q,paid+targets,strict=True):
        inst.require(host.detail(original,w)==(m,z))
        inst.require(z==chosen[3]*inst.width(*m,*chosen[2]))
    scores = {}
    for label,n in (('identified',stop),('final',32)):
        scores[label] = rate(paid[:n],answers[:n],targets,truth)
    inst.require(scores['final']['hits']==128)
    stats = host.charges(words)
    inst.require(stats==dict(resets=32,replies=32,lengths=list(map(len,words)),
                              glyphs=sum(map(len,words)),weight_settings=sum(map(len,words))))
    return dict(key=key,kind=kind,chosen=chosen,tape=tape,charges=stats,identification=stop,
                paid16=digest([words[:16],answers[:16]]),reference=digest(truth),scores=scores)


def verify():
    cert = certificate.verify()
    data,table = [],{}
    for kind in host.KINDS:
        rows = [trial(g,kind) for g in range(61200,61208)]
        data.extend(rows)
        sums = Counter()
        for row in rows:
            sums.update({k:v for k,v in row['charges'].items() if k!='lengths'})
            sums.update({k:v for k,v in row['scores']['final'].items() if k in ('hits','exact','absolute')})
            sums['designs'] += row['tape']['calibration']['designs']
            sums['identification'] += row['identification']
        table[kind] = dict(total=sums,observations=[r['identification'] for r in rows])
    return dict(certificate=cert,summary=table,rows=data)


if __name__=='__main__':
    print(json.dumps(verify(),sort_keys=True,separators=(',',':')))
