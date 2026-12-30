"""Small falsification checks, independent of the trained weights."""
from itertools import product
import unittest
from unittest.mock import patch
import numpy as np
if __package__:
    from . import probe_review as p
else:
    import probe_review as p


def equivalent(a,b,relabeled=False):
    g,l,h=a
    f,m,k=b
    frontier=[(0,0)]
    seen=set()
    while frontier:
        i,j=frontier.pop()
        if (i,j) in seen:
            continue
        if h[i]!=k[j] or (not relabeled and l[i]!=m[j]):
            return False
        seen.add((i,j))
        frontier.extend(zip(g[i],f[j]))
    return True


def toy():
    return [
        p.pack([[1,0,1,0],[0,1,1,0]],[0,1],[0,1]),
        p.pack([[2,0,1,0],[0,1,2,0],[0,2,1,0],[3,3,3,3]],[0,1,1,3],[0,1,1,2]),
        p.pack([[1,0,1,0],[0,1,1,0]],[0,2],[0,1]),
        p.pack([[1,0,1,0],[0,1,1,0]],[0,1],[0,2]),
    ]


class Probe(unittest.TestCase):
    def test_joint_equivalence(self):
        from lab import patch_probe
        models=toy()
        bank,heads=p.sample_bank(models)
        for relabel,expected in ((False,[0,2,3]),(True,[0,3])):
            self.assertEqual(p.representatives(models,relabel)[0],expected)
            self.assertEqual(patch_probe.classes(bank,heads,p.Counter(),relabel).tolist(),expected)
        # An unseen disconnected state contributes refinement work only.
        self.assertEqual(p.quotient(models[0])[0],p.quotient(models[1])[0])

    def test_exhaustive_quotient(self):
        from lab import patch_probe
        machines=[]
        for a,b,c,d in product(range(2),repeat=4):
            for l0,l1,h0,h1 in product(range(2),repeat=4):
                machines.append(p.pack([[a,b,0,0],[c,d,0,0]],[l0,l1],[h0,h1]))
        for i,x in enumerate(machines):
            code=p.quotient(x)[0]
            self.assertEqual(code,patch_probe.behavior(*x,p.Counter()))
            for y in machines[:i]:
                self.assertEqual(p.quotient(y)[0]==code,equivalent(x,y))

    def test_direct_pairwise(self):
        models=toy()
        reps,cost=p.representatives(models,False)
        goals,codes=p.outputs(models,reps,cost)
        indices=[0,7,125,237,2020,4095]
        observed=codes[indices]
        mean,_,_=p.residual(observed,goals)
        for i,w in enumerate(observed):
            errors=0
            for a,code in enumerate(w):
                same=[j for j,v in enumerate(w) if v==code]
                errors+=sum(sum(x!=y for x,y in zip(goals[a],goals[b])) for b in same)/len(same)
            self.assertAlmostEqual(mean[i],errors/(len(w)*96))
            self.assertEqual(p.disagreement(observed)[i],sum(x!=y for x in w for y in w))

    def test_blocking_and_fallback(self):
        models=[toy()[0]]
        paid=[(list(w),[]) for w in p.WORDS[:-1]]
        decision,_=p.inquiry(models,paid,411)
        self.assertEqual(decision['word'],[3]*6)
        self.assertEqual((decision['gini'],decision['minimum'],decision['short']),(0,None,0))
        self.assertEqual(decision['cost']['advance'],5460)

    def test_reset_in_code(self):
        high=p.pack([[0]*4],[3],[1])
        low=p.pack([[0]*4],[0],[1])
        d,_=p.inquiry([low,high],[],301)
        self.assertEqual(d['reply'],[0,16383])
        self.assertEqual(d['short'],64)
        self.assertEqual(d['word'],[0]*6)

    def test_commitment_before_reply(self):
        # Host perturbation only after all four purchase decisions. The final
        # answer is outside support and must remain in the stored stream.
        from morphism.probes import purchase
        base=dict(graph=[[0]*4],labels=[0])
        prefix=[([0]*5,[0]*6) for _ in range(8)]+[(list(w),[0]*7) for w in p.WORDS[:4]]
        def test(alter):
            asked=[]
            def host(w):
                asked.append(w)
                return [0]*6+[int(alter and len(asked)==4)]
            proof=purchase(base,prefix,host,7,None)
            self.assertEqual(asked,[e['forecast']['word'] for e in proof['events']])
            return proof
        a,b=test(False),test(True)
        self.assertEqual([e['commitment'] for e in a['events']],[e['commitment'] for e in b['events']])
        self.assertEqual(b['events'][-1]['match'],0)
        self.assertEqual(b['rows'][-1][1][-1],1)
        original=p.forecast
        with patch.object(p,'forecast',wraps=original) as probe:
            p.replay(base,prefix,7,None,([],None),b,None)
            self.assertEqual(probe.call_count,4)
        b['events'][1]['commitment']='0'*64
        with self.assertRaisesRegex(ValueError,'before reply'):
            p.replay(base,prefix,7,None,([],None),b,None)


if __name__=='__main__':
    unittest.main()
