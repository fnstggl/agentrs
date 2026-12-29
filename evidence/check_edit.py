"""Reconcile costs and paired outcomes without using the investigator."""
import sys
import json
from statistics import mean
from math import hypot, isclose


def verify(data):
    assert len(data)==12
    for i,b in enumerate(data):
        assert (b['i'],b['seed'])==(i,2143000+i*3000)
        for v in (b['direction'],b['foil']):
            assert abs(hypot(*v)-1)<1e-6
        assert [(r['mode'],r['j']) for r in b['rows']]==[(k,j) for j in range(2) for k in ('related','changed')]
        for r in b['rows']:
            assert r['live']==r['score']['history'][1]
            assert r['live_fits']==8800*7*25
            assert r['fits']==8800*(7*25*2+2*(6*7+1))
            for seq in ([t[0] for t in r['trace']],r['other']):
                assert len(seq)==len(set(seq))==24 and min(seq)>=0 and max(seq)<48
            for key in ('first','final'):
                assert isclose(hypot(*r[key][2][1:]),1,abs_tol=1e-5)
    out={}
    for mode in ('related','changed'):
        blocks=[[q for q in b['rows'] if q['mode']==mode] for b in data]
        rows=sum(blocks,[])
        rec=out[mode]=dict(ms=mean(r['live'] for r in rows),rebuilt=len(rows),
                 fits=sum(r['fits'] for r in rows),live_fits=sum(r['live_fits'] for r in rows),
                 changed_tree=sum(r['first'][0]!=r['final'][0] for r in rows),
                 changed_gate=sum(r['first'][2]!=r['final'][2] for r in rows),
                 same_as_replay=sum(r['score']['replay'][1]==r['live'] for r in rows))
        for name in ['reference',*rows[0]['score']]:
            alt=lambda r:r['reference'] if name=='reference' else r['score'][name][1]
            vals=[mean(alt(r)-r['live'] for r in b) for b in blocks]
            rec[name]=[mean(vals),sum(v>0 for v in vals),mean(sorted(vals)[:-1])]
    return out


if __name__=='__main__':
    data=[json.loads(l) for p in sys.argv[1:] for l in open(p)]
    print(json.dumps(verify(data),indent=2))
