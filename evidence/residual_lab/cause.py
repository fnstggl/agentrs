"""Diagnose post-lock disagreement from archived evidence only."""
from .practice import read,load
from .infer import Generator
from interlock.host import offers,Device
from random import Random
import numpy as np
import json
from collections import Counter
from lab.interlock import scores,simulate,all_programs

def grade():
    archived={(r['group'],r['kind'],r['side']):r for r in map(json.loads,open('interlock/rows.jsonl'))}
    result={}
    for h in range(20,28):
        g=Generator(load(h))
        for q in read('audit'+str(h)):
            k=q['kind']
            if k not in ('latch','reset'):continue
            r=archived[h,k,q['side']]
            method=q['buyer']
            values=r['replies'] if method=='original' else r['replies'][:8]+[x[1] for x in r['own'][method]['tape']]
            rng=Random(918652+r['tape'])
            x=[[rng.choice([0,63]) for _ in range(7)]+[63*(j%2)] for j in range(8)]
            x+=[offers(r['tape'],i)[event['chosen']] for i,event in enumerate(q['log'])]
            s=result.setdefault(method,{}).setdefault(k,Counter())
            idx=g.items.index((tuple(q['code']) if q['code'] else None,tuple(q['binding'])))
            y=g.simulate(np.array([idx]),x)[0]
            head=q['outputs']['16']['outputs']['joined'][1]
            pred=np.asarray(head)[y]
            assert np.array_equal(pred[:16],values[:16])
            n=q['counts']['joined']['ties']
            s['initially_ambiguous']+=int(n>1)
            if q['correct_language']:s['exact']+=1
            else:
                s['wrong']+=1
                s['contradicted_17_24']+=int(any(pred[16:24]!=values[16:24]))
                s['contradicted_17_32']+=int(any(pred[16:]!=values[16:]))
                s['contradicted_only_after24']+=int(all(pred[16:24]==values[16:24]) and any(pred[24:]!=values[24:]))
            s['unique32']+=int(q['counts']['rebuild']['ties']==1)
            if method=='original' and q['outputs']['16']['outputs']['engineered'][2]!=q['outputs']['16']['outputs']['joined'][2]:
                # Check exact risk tie against the supplied-library winner.
                rng=Random(857)
                probes=[[rng.randrange(64) for _ in range(12)] for _ in range(128)]
                fixed=all_programs()
                err,H=scores(simulate(fixed,x[:16]),values[:16])
                ids=np.flatnonzero(err==0)
                assert len(ids)==n
                votes=np.take_along_axis(H[ids],simulate(fixed[ids],probes),axis=1).astype(np.int64)
                v=votes.sum(0)
                a=np.asarray(head)[g.simulate(np.array([idx]),probes)[0]]
                b=simulate(np.array([r['trees']['best']]),probes)[0]
                b=np.array(r['caps']['16']['outputs']['best'][1])[b]
                assert (q['binding'][3]==0)==(r['trees']['best'][3]==0)
                assert ((a*n-v)**2).sum()==((b*n-v)**2).sum()
                s['different_tied_choices']+=1
    return result
if __name__=='__main__':print(json.dumps(grade(),indent=1))
