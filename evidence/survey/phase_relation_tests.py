"""Conventional relative projection tests on disjoint, fixed synthetic inputs."""
from hashlib import sha256
import json
import resource
import time
import unittest

from lab import relative,traverse
if __package__:
    from . import phase,phase_relation
    from .phase_tests import commands,paths,field,read
else:
    import phase,phase_relation
    from phase_tests import commands,paths,field,read


def process(k,style,seed,n):
    spec={'kind':k,'field':field(seed)}
    x=commands(style,seed)[:n]
    y=[read(spec,v,-1) for v in x]
    base,w=phase.solve(x,y)
    start=time.process_time()
    candidates,work=phase_relation.solve(x,y)
    graphs={m:(relative.build(**s) if 'code' in s else traverse.build(**s)) for m,s in candidates.items()}
    raw={m:g.dump() for m,g in graphs.items()}
    elapsed=time.process_time()-start
    assert candidates['phase']==base and work['phase']==w
    diag=work['projection']
    assert diag['unrestricted_q']+1.e-10>=diag['projected_q']>=max(diag['phase_q'],diag['prior_q'])-1.e-10
    z=list(paths(seed))
    truth=[[abs(b) for b in read(spec,v)] for v in z]
    results={}
    for name,g in graphs.items():
        out=[g.run(v)[1:] for v in x]
        assert all([-a for a in row]==t for row,t in zip(out,y))
        v=candidates[name]
        if 'code' in v:
            assert len(v['values'])==576 and sum(abs(i)==31 for i in v['values'])==diag['known']
            assert all(base['field'][i]==int(s>0) for i,s in enumerate(v['values']) if abs(s)==31)
            if name=='prior':
                assert v['tau']==relative.FIXED
        hits=sum(sum(a==b for a,b in zip(g.run(word)[1:],reply)) for word,reply in zip(z,truth))
        results[name]=dict(hits=hits,artifact=sha256(raw[name].encode()).hexdigest(),nodes=len(g.ops),
                           units=len(g.ops)+sum(len(i[2]) for i in g.ops if i[0]=='gather'),cells=len(g.initial))
    return dict(law=k,seed=seed,protocol=style,n=n,cpu_all_exports=elapsed,arms=results,projection=diag)


class Tests(unittest.TestCase):
    def test_controls(self):
        for spec in [dict(kind='flat'),dict(kind='key',direction=3)]:
            x=commands('independent',13)[:16]
            y=[read(spec,v) for v in x]
            models,_=phase_relation.solve(x,y)
            self.assertEqual(models,dict(phase=spec,prior=spec,projected=spec))

    def test_signed_replay(self):
        x=commands('linked',13)[:16]
        y=[read(dict(kind='lag',field=field(13)),w) for w in x]
        a=phase_relation.solve(x,y)
        self.assertEqual(a,phase_relation.solve(x,[[-i for i in z] for z in y]))

    def test_program(self):
        process('run','independent',13,16)
        self.assertEqual(phase_relation.FIXED,relative.FIXED)


if __name__=='__main__':
    rows=[process(k,style,seed,n) for seed,style in ((13,'independent'),(13,'straight'),(29,'dense'))
          for k in ('lag','run') for n in (16,32)]
    print(json.dumps(dict(cases=rows,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                     sort_keys=True,indent=1))
