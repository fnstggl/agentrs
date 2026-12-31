"""Structural tests independent of the simulator and released solvers."""
import random
import unittest
if __package__:
    from . import paths as p, support as s
else:
    import paths as p,support as s


class Proof(unittest.TestCase):
    def test_footprint(self):
        rng=random.Random(771)
        for kind in p.LAWS:
            for _ in range(8):
                perm=rng.sample(p.NATURAL,30)
                words=[rng.randrange(p.FULL+1) for _ in range(16)]
                terms=p.footprint(kind,perm)
                expected=[int(any((u&a)==a and (v&b)==b for a,b in terms))
                          for u,v in zip([0]+words,words)]
                self.assertEqual(p.replay(kind,perm,words),expected)
                for other in p.LAWS:
                    alt=rng.sample(p.NATURAL,30)
                    q=p.separator(kind,perm,other,alt)
                    self.assertEqual(sum(v.bit_count() for v in q['on']),5)
                    self.assertEqual(sum(v.bit_count() for v in q['off']),6)
                    cube=[(rng.randrange(1<<30)|a)&~b for a,b in zip(q['on'],q['off'])]
                    for x in [cube,q['word']]:
                        self.assertNotEqual(p.replay(kind,perm,x)[-1],p.replay(other,alt,x)[-1])
                    self.assertEqual(len(q['word']),1+int(kind==other=='Staged'))

    def test_symmetries(self):
        for k in p.LAWS:
            self.assertIsNone(p.separator(k,p.NATURAL,k,s.action((1,0,2),51,False)))
        rev=s.action((0,1,2),0,True)
        self.assertIsNone(p.separator('Through',p.NATURAL,'Through',rev))
        self.assertIsNotNone(p.separator('Staged',p.NATURAL,'Staged',rev))
        with self.assertRaises(ValueError):
            p.footprint('Through',[0]*30)

    def test_activation(self):
        x,_,a,j=s.activation()
        self.assertEqual(a[5],96)
        for b in (0,1,0xff,0x15555,p.FULL):
            self.assertEqual(s.fixed_marginal(j,b,b),s.F(a[b.bit_count()],s.comb(30,b.bit_count())))
            self.assertEqual(s.fixed_marginal(j,b,0),0)
        self.assertEqual(s.fixed_marginal(j,p.FULL,p.FULL),1)
        self.assertEqual(s.fixed_bound('Through',[[0]*8])['max_distinguishable'],1)
        self.assertEqual(s.fixed_bound('Staged',[[0]*8])['max_distinguishable'],1)
        self.assertEqual(s.uniform_limit(2,1,s.F(1,4)),s.F(3,4))
        self.assertEqual(sum(a),x*(1<<30))

    def test_cut(self):
        self.assertEqual(len(p.CUTS),38)
        for cut in p.CUTS:
            closed=sum(1<<e for e in cut)
            mask=p.FULL^closed
            self.assertEqual(p.replay('Through',p.NATURAL,[mask]),[0])
            self.assertEqual(p.replay('Through',p.NATURAL,[mask|(1<<e) for e in cut]),[1]*6)

    def test_classifier(self):
        word=p.class_order()
        self.assertEqual(len(word),8)
        codes=set()
        for j in range(8,30):
            code=tuple(v>>j&1 for v in word)
            self.assertTrue(code[0] and not all(code[1:6]))
            codes.add(code)
        self.assertEqual(len(codes),22)
        self.assertEqual(p.replay('Through',p.NATURAL,word)[:6],[1]*6)
        self.assertEqual(p.replay('Staged',p.NATURAL,word)[0],0)


if __name__=='__main__':
    unittest.main()
