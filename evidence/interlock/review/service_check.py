"""Internal service trace check. Run with PYTHONPATH=. from evidence/."""
import hashlib
from itertools import product
import json
from pathlib import Path
from random import Random

import numpy as np

from interlock.review import reader as r
from interlock.review.live_check import assembly

MODES = ('cache','pooled','remove','replay','retained','sufficient')
INTERVALS = {'multi': [8,12,16,24,32], 'final': [32]}
SPEC = np.array(r.LIB)
GROUPS = range(20,28)
KEYS = [(g,k,b) for g,b,k in product(GROUPS,range(2),r.CLASSES)]


def read(name):
    data = Path('interlock',name+'.jsonl').read_bytes()
    return list(map(json.loads,data.splitlines())),hashlib.sha256(data).hexdigest()


def audit(rec, row, prior):
    h,k,b = key = tuple(rec[x] for x in ('group','kind','side'))
    r.check(tuple(row[x] for x in ('group','kind','side'))==key, 'foreign row')
    wires = r.bind(h,b)
    seed = row['tape']
    rng = Random(918652+seed)
    words = [[63*rng.randrange(2) for _ in range(7)] + [63*(j%2)] for j in range(8)]
    tape = row['own']['information']['tape']
    r.check(len(tape)==24 and rec['units']==row['own']['information']['charge']==320,'payment')
    for j,(i,y) in enumerate(tape):
        w = r.menu(seed,j)[i]
        r.check(r.host(wires,k,w)==y,'paid response')
        words.append(w)
    yy = np.array([r.host(wires,k,w) for w in words])
    r.check(yy[:8].tolist()==row['replies'][:8],'commissioning')
    held = r.judge(h)
    gold = r.truth_bits(wires,k,held)
    frames = r.bitmap(held)
    # Compute binary responses once, then restrict the feature calculator
    # and holder to each prefix. Both labels are present by 8.
    paid = r.bitmap(words)
    mask = np.array([r.eval_bits(s,paid) for s in r.LIB],np.uint64)[:,None]
    val = (mask >> np.arange(32,dtype=np.uint64)) & 1
    mismatch = np.cumsum(val != yy,axis=1)
    bank=[]
    selected={}
    checked=0
    for n in range(8,33):
        checked += (8*len(r.LIB) if n==8 else len(ids))
        ids=np.flatnonzero((mismatch[:,n-1]==0)|(mismatch[:,n-1]==n))
        polarity=mismatch[ids,n-1]//n
        p,t,v=SPEC[ids,4:].T
        features = np.column_stack([np.ones(len(ids)),p<0,*[p==x for x in range(4)],
                       *[t==x for x in range(3)],*[v==x for x in range(3)],
                       val[ids,:n].mean(1),polarity,1-polarity,
                       np.zeros(len(ids)),np.full(len(ids), yy[:n].mean())])
        flat=features@prior
        retained=flat+.01*np.isin(ids,bank)
        bank=ids[np.argsort(-retained,kind='stable')[:8]]
        selected[n] = len(ids),checked,{'sufficient':ids[0],'cache':ids[np.argmax(flat)],'retained':bank[0]}
    for svc,points in INTERVALS.items():
        r.check(sorted(rec[svc])==list(MODES),'methods')
        for method,rows in rec[svc].items():
            r.check([x['n'] for x in rows]==points,'requests')
            work=rejects=start=cpu=0
            prev=len(r.LIB)
            for x in rows:
                n=x['n']
                left,steps,algorithms=selected[n]
                name='retained' if method=='replay' else 'cache' if method in ('pooled','remove') else method
                j=algorithms[name]
                inv=int(val[j,0] != yy[0])
                spec=r.LIB[j]
                bits=r.eval_bits(spec,frames) ^ (((1<<128)-1)*inv)
                r.check(bits==x['bits'] and 128-(gold^bits).bit_count()==x['correct'], 'predictions')
                r.check(len(assembly(spec)[0])==x['serialized'],'serialization')
                if method in ('replay','pooled'):
                    work += steps if method=='replay' else n*len(r.LIB)
                    rejects += len(r.LIB)-left
                else:
                    work = steps if method in ('retained','remove') else work+(n-start)*prev
                    rejects = len(r.LIB)-left
                r.check(x['rejects']==rejects and x['measured']==work<=10_000_000, 'cumulative work')
                r.check(cpu<x['cpu_ns']<=30_000_000_000 and 0<=x['stored']<64_000_000,'logged limits')
                cpu=x['cpu_ns']
                start,prev=n,left
    return key


def summarize(data,name):
    def ns(mode):
        return np.array([z[name][mode][-1]['cpu_ns'] for z in data]).reshape(8,8).sum(1)
    def scores(mode):
        return np.array([[x['correct'] for x in z[name][mode]] for z in data])
    retained=ns('retained')
    result={}
    for mode in MODES:
        cpu=ns(mode)
        delta=.9*cpu-retained
        vals=delta[np.random.default_rng(121).integers(8,size=(20000,8))].sum(1)
        result[mode]=dict(cpu_s=cpu.sum()/1e9, correct=scores(mode).sum(0).tolist(),
                          equal_to_retained=all([x['bits'] for x in z[name][mode]]==
                              [x['bits'] for x in z[name]['retained']] for z in data),
                          groups_meeting_margin=int((delta>=0).sum()),
                          margin_s=[delta.sum()/1e9,*np.quantile(vals/1e9,[.025,.975]).tolist()])
    return result


if __name__ == '__main__':
    rows,h1=read('rows')
    data,h2=read('services')
    ranks,h3=read('training')
    prior={p['history']:np.array(p['rank']) for p in ranks}
    r.check([audit(x,y,prior[x['group']]) for x,y in zip(data,rows,strict=True)]==KEYS,'membership')
    print(json.dumps(dict(hashes=[h1,h2,h3],peak_kib=max(x['peak'] for x in data),
                          requests=sum(map(len,INTERVALS.values()))*len(KEYS)*len(MODES),
                          **{k:summarize(data,k) for k in INTERVALS}),sort_keys=True))
