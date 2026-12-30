"""Post-decision. Re-evaluate every prediction, including stopped arms."""
from verify import check,reference,digest
from grammar import Code,embed,geometry,apply,head,export
from collections import Counter
import json,sys
import numpy as np

def replay(z):
    tokens,y=reference(z)
    x=tokens[:72]%31
    ix=z['idx']
    assert len(ix)==len(set(ix))==32 and ix[:8]==list(range(8))
    stopped=False
    for j,(key,a,r,p) in enumerate(z['asks'],8):
        old=np.array(ix[:j])
        obj=json.loads(p)
        assert key==digest(obj) and a==ix[j] and r==y[a] and obj['previous_stop']==stopped
        assert len(obj['parents'])==len(obj['forecast'])
        for code,forecast in zip(obj['parents'],obj['forecast']):
            c=Code(*code)
            g=export(c,embed(c,x),old,y[old],x.shape[1])
            part=apply(g,x)
            assert (head(part,old,y[old])[part]).tolist()==forecast
        req=obj['request']
        free=[i for i in range(72) if i not in ix[:j]]
        if z['mode']=='coverage':
            assert req==max(free,key=lambda i:((x[i]-x[old])**2).sum(1).min())
        elif z['mode']=='fixed' or stopped:assert req is None
        else:
            vals=obj['values']
            assert len(vals)==len(free)+1 and vals[-1]==0.
            assert req==(free[int(np.argmax(vals))] if max(vals)>0 else None)
        if req is None:
            stopped=True
            assert a==free[0]
        else:assert req==a
    assert ix[16:]==[j for j in range(72) if j not in ix[:16]][:16]
    return check(z)

def summary(rows):
    for k in ('iris','wine'):
        for mode in ['fixed','trained','blind','coverage']:
            group=[z for z in rows if z['name']==k and z['mode']==mode]
            p=[sum(json.loads(a[-1])['request'] is not None for a in z['asks']) for z in group]
            print(k,mode,'purchases',p,'total',sum(z['total'] for z in group))
            for n in ['16','32']:
                print(n,{a:sum(z['outputs'][a][n]['hits'] for z in group)
                    for a,t in group[0]['outputs'].items() if n in t})
            if mode=='fixed':
                print('oracle over archive, ever survived, last offers, last survived',
                    [sum(max(t[-1] for t in z['hindsight'] if t[i]) for z in group) for i in range(4)])
                print('birth and excess correct',[z['chosen'] for z in group])
    print('distinct issued actions trained/blind',sum(z['idx']!=f['idx'] for z,f in zip(rows[1::4],rows[2::4])))
    print('total acquisition-phase CPU seconds',sum(z['base_with_archive_ns'] for z in rows)*1e-9)
    print('replays',sum(replay(z) for z in rows))

if __name__=='__main__':
    rows=[z for z in map(json.loads,open(sys.argv[1])) if 'outputs' in z]
    assert [(z['name'],z['seed'],z['mode']) for z in rows]==[(k,s,m)
       for k in ('iris','wine') for s in range(700,704) for m in ('fixed','trained','blind','coverage')]
    summary(rows)
