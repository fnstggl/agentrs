"""Standalone locked reader. Estimates pair whole histories, including twins."""
from pathlib import Path
import json,sys
import numpy as np


def read(paths):
    return [json.loads(line) for p in paths for line in Path(p).read_text().splitlines()]


def leaves(t):
    if type(t) is int:
        return [t]
    assert len(t)==3 and t[0] in (0,1)
    return leaves(t[1])+leaves(t[2])


def transitions(t):
    if type(t) is int:
        return []
    out=[]
    for side,u in enumerate(t[1:]):
        if type(u) is int:
            continue
        out.extend(transitions(u))
        for pos,v in enumerate(u[1:]):
            if type(v) is list:
                out.append((u[0],2*t[0]+side,2*v[0]+pos))
    return out


ARMS=('live','flat','independent','repeat','foreign','fixed')
def verify(data,practice,banks):
    assert len(data)==len(practice)==len(banks)==16
    for i,(h,p,b) in enumerate(zip(data,practice,banks)):
        assert h['i']==p['i']==b['i']==i and p['seed']==b['seed']==15946000+3000*i
        assert len(p['links'])==2 and all(sorted(z)==list(range(4)) for z in p['links'])
        for mode in ('full','repeat','foreign'):
            z=np.array(p[mode])
            assert z.shape==(2,4,4) and z.min()>=0 and z.sum()<8.0001
        assert len(h['rows'])==4
        for row in h['rows']:
            assert set(row)==set(ARMS)
            assert row['fixed']['ids']==row['live']['ids']
            assert row['fixed']['loss'][0]==row['flat']['loss'][0]
            for v in row.values():
                assert v['fits']==284192
                assert len(v['ids'])==len(set(v['ids']))==4 and all(type(j) is int and 0<=j<48 for j in v['ids'])
                assert np.shape(v['trace'])==(4,3) and np.isfinite(v['trace']).all()
                assert len(v['loss'])==5 and min(v['loss'])>=0 and np.isfinite(v['loss']).all()
                assert np.isfinite(v['held']) and v['held']>=0
                assert len(v['final'])==8 and all(sorted(leaves(t))==list(range(5)) for t in v['final'])


def summary(data,practice,banks):
    verify(data,practice,banks)
    draws=np.random.default_rng(815).integers(16,size=(5000,16))
    def interval(d):
        v=d.reshape(16,-1).mean(1)
        return [float(v.mean()),*np.quantile(v[draws].mean(1),[.025,.975]).tolist()]
    def test(d):
        v=d.reshape(16,-1).mean(1)
        a=interval(v)
        omit=float(np.sort(v)[:-1].mean())
        return dict(gain=a,positive=int((v>0).sum()),omit=omit,passed=a[1]>0 and omit>0)
    def pull(k,fn):
        return np.array([[fn(r[k]) for r in h['rows']] for h in data])
    recovery={}
    target=np.array([h['links'] for h in practice])
    for k in ('full','repeat','foreign','independent'):
        v=np.array([h['full' if k=='independent' else k] for h in practice])
        if k=='independent':
            v=v.sum(2,keepdims=True)*v.sum(3,keepdims=True)/v.sum((2,3),keepdims=True).clip(min=1e-12)
        prob=(v+.1)/(v.sum(3,keepdims=True)+.4)
        true=np.take_along_axis(prob,target[...,None],3)
        ties=(prob==prob.max(3,keepdims=True))
        recovery[k]=dict(correct=int((prob.argmax(3)==target).sum()),p=interval(true),
                         tied_accuracy=interval(np.take_along_axis(ties/ties.sum(3,keepdims=True),target[...,None],3)))
    ref=pull('live',lambda v:v['loss'])
    scores={}
    for k in ARMS:
        a=pull(k,lambda v:v['loss'])
        d=a-ref
        hits=a<=.1
        first=np.where(hits.any(2),hits.argmax(2)+8,13)
        exported=[]
        for i,h in enumerate(data):
            row=[]
            for record in h['rows']:
                edges=[edge for t in record[k]['final'] for edge in transitions(t)]
                row.append(np.mean([target[i,q,p]==r for q,p,r in edges]))
            exported.append(row)
        s=dict(all=test(d),aligned=test(d[:,:2]),counter=interval(d[:,2]),branched=interval(d[:,3]),
               avg=float(a.mean()),mse=a.mean((0,1)).tolist(),strata=a.mean((0,2)).tolist(),
               aligned_curve=a[:,:2].mean((0,1)).tolist(),held_gain=interval(pull(k,lambda v:v['held'])-a[:,:,-1]),
               exported=np.mean(exported,0).tolist(),terminal=interval(d[:,:,-1]),growth=interval(d[:,:,-1]-d[:,:,0]),
               changed=int(np.any(pull(k,lambda v:v['ids'])!=pull('live',lambda v:v['ids']),axis=2).sum()),
               first=[int((first==n).sum()) for n in range(8,14)],above=int((a[:,:,-1]>.1).sum()),
               seconds=float(pull(k,lambda v:v['cpu']+v['grade_cpu']).sum()))
        scores[k]=s
    base=[scores[k] for k in ('repeat','flat','independent','foreign')]
    conditional=all(s['aligned']['passed'] for s in base)
    general=conditional and all(s['all']['passed'] and min(s['counter'][0],s['branched'][0])>=-.01 for s in base)
    return dict(scores=scores,recovery=recovery,conditional=conditional,general=general,
                seconds=dict(bank=sum(v['cpu'] for v in banks),practice=sum(v['cpu'] for v in practice),
                             test=sum(v['cpu'] for v in data)))


if __name__=='__main__':
    base=Path(__file__).parent
    print(json.dumps(summary(read(sys.argv[1:]),read([base/'motif_practice.jsonl']),
                              read([base/'motif_banks.jsonl'])),indent=1,allow_nan=False))
