"""Check that the independent buyer really fits through the fixed D01 port."""
import sys,time,resource,json
from pathlib import Path
from itertools import product
import numpy as np
from lab.spacing import check,build,features,fit,predict,score
from work.route import canonical,digest
from .host import KINDS,charges,detail,font,goals
from .rank import read

HERE = Path(__file__).parent


def replay(x,y):
    def ask(w):
        check(len(calls)<len(x) and w==x[len(calls)])
        calls.append(w)
        return y[len(calls)-1]
    from .review.instrument import run
    calls = []
    result,tape = run(ask)
    check(calls==x and tape['y']==y)
    return result,tape


def evaluate(key,kind,x,y,model):
    raw = build(*model).dump()
    q = goals(key)
    spec = font(key,kind)
    z = features(raw,x)
    w = fit(z,y)
    sign = 1 if sum(y)>=0 else -1
    check(w.shape==(3,) and sign==spec[3])
    check(features(raw,q,True).tolist()==[list(detail(spec,t)[0]) for t in q])
    truth = [detail(spec,t)[1] for t in q]
    pred = predict(features(raw,q),w,sign)
    a,b,c = spec[2]
    env = []
    for n in range(24,49):
        upper = {'Keep':0,'Flip':0,'Fuse':n//2}.get(kind,n-1)
        for j in range(upper+1):
            for weight in (0,n):
                d = (n*a+weight*b-j*c)/8
                env.append(abs(sign*(w@[n,weight,j])-d))
    # The continuous bound extends to all 0 <= weight <= n by linearity.
    check(max(env)<=15/16+1e-9)
    check(score(pred,truth)[0]==128)
    return dict(key=key,kind=kind,graph=digest(raw.encode()),size=len(raw),rank=int(np.linalg.matrix_rank(z)),
                w=w.tolist(),real_worst=max(env),hits=score(pred,truth),answers=digest(canonical(pred.tolist())))


def run():
    data = json.loads((HERE/'review'/'scan_check.json').read_bytes())
    locks = {(d['key'],d['kind']):d['prefix'] for d in read()}
    verified = []
    for (k,g),item in zip(product(KINDS,range(61200,61208)),data['rows'],strict=True):
        check((g,k)==(item['key'],item['kind']))
        t = item['tape']
        x,y = t['x'],t['y']
        check(len(x)==len(y)==32 and charges(x)==item['charges'])
        check(all(1<=len(w)<=16 for w in x))
        check(y==[detail(font(g,k),w)[1] for w in x])
        if k in KINDS[3:]:
            check(locks[g,k]==[x[:16],y[:16]])
        spec,recovered = replay(x,y)
        check(canonical(spec)==canonical(item['chosen']) and t==recovered)
        row = evaluate(g,k,x,y,spec[:2])
        check(row['answers']==item['scores']['final']['prediction'])
        verified.append(row)
    return verified


if __name__=='__main__':
    start = time.process_time()
    print(canonical(run()).decode())
    print(time.process_time()-start,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,file=sys.stderr)
