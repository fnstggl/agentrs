"""Independent candidate and evidence perturbations."""
import itertools
import unittest
if __package__:
    from . import certificates as r
else:
    import certificates as r


class Certificates(unittest.TestCase):
    def test_nonoverlap(self):
        a,b=0b101111,0b111001111
        expected=[r.pack(sum(i),sum(j)) for i in itertools.combinations(r.bits(a),2)
                  for j in itertools.combinations(r.bits(b),3) if not set(i)&set(j)]
        self.assertEqual(expected,r.enumerate_routes(r.pack(a,b),True).tolist())
        c=r.Counter()
        self.assertEqual(len(r.screened(r.pack(a,b),True,[r.pack(a,b)],c)),0)
        self.assertEqual(c['filterchecks'],len(expected))

    def test_complete_residual(self):
        # Six edge-disjoint straight or all-offset routes. Pay five,
        # leaving exactly one implied residual route.
        p=list(range(30))
        terms=[]
        for i in range(3):
            for d in range(2):
                terms.append(sum(1<<(6*k+2*((i+d*k)%3)+d) for k in range(5)))
        x=r.OPEN+[[r.FULL,*terms[:5],0,0]]
        y=r.run('Through',p,x)
        z=r.extract(x,y)
        self.assertEqual(z['proved'],[[0,v] for v in terms])
        self.assertTrue(z['witnesses'][-1][1])
        fp={r.pack(*v) for v in r.footprint('Through',p)}
        r.validate_paths(z,fp)
        z['proved'][0][1]^=3
        with self.assertRaises(ValueError):
            r.validate_paths(z,fp)

    def test_staged_exclusions(self):
        p=list(range(30))
        u=1+64
        v=4096+262144+16777216
        u2,v2=u*4,v*4
        x=r.OPEN+[[r.FULL,0,u,v,u2|v,v2|u,0,0]]
        z=r.extract(x,r.run('Staged',p,x))
        self.assertEqual(z['proved'][:2],[[u,v],[u2,v2]])
        z['proved'][1].reverse()
        with self.assertRaises(ValueError):
            r.validate_paths(z,{r.pack(*q) for q in r.footprint('Staged',p)})

    def test_forecast_mutation(self):
        t=dict(work=dict(mode=0,queries=2,nroutes=0,groups=0,decoded=0,negatives=0,
                 filterchecks=0,probe_options=0,probe_rows=0,probes=0,scouts=7,
                 unresolved=0,candidate_bits=0,restarts=0,evals=0,steps=0,improved=0,
                 accepted=0,picks=0,errors=0),pairs=[0]*8,patterns=[0]*8,bank=[],proved=[])
        def z():
            return r.extract(r.OPEN,[[0]*8]*2)
        word,_,_=r.next_order(z(),2)
        self.assertEqual(r.menu(z(),word,t,2),'basic')
        for item in (dict(t,patterns=[1]*8),dict(t,proved=[[0,31]]),
                     dict(t,work=dict(t['work'],filterchecks=9))):
            with self.assertRaises(ValueError):
                r.menu(z(),word,item,2)
        word[0]^=1
        with self.assertRaises(ValueError):
            r.menu(z(),word,t,2)


if __name__=='__main__':
    unittest.main()
