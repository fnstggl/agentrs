"""Generated fixtures outside the trial and adverse traces for the reader."""
from fractions import Fraction
from itertools import product
from math import prod
from random import Random
import unittest
if __package__:
    from . import integer_read as vm,setting as s
else:
    import integer_read as vm,setting as s


class Assembly(unittest.TestCase):
    def test_reference(self):
        g=984153
        r=Random(g)
        bits=[r.getrandbits(1) for _ in range(5)]
        forbid=[r.randrange(4) for _ in range(5)]
        f,m=r.choice((1,3,5)),r.choice((1,3,5))
        flip=r.getrandbits(1)
        # Include legal designs of all lengths with independent source bits.
        words=[[],[0,1]]
        for n in range(2,32):
            a=[]
            for _ in range(1+n%6):
                i,j=r.sample(range(4),2)
                a.append(8+16*r.randrange(5)+4*i+j if r.randrange(3) else r.randrange(8))
            words.append(a)
        for law in s.LAWS:
            def accepts(w,setting):
                for t in w:
                    if t<8:
                        i,b=divmod(t,2)
                        if b and law=='Rewire':
                            i=1+(i%3) if i else i
                        if setting[i]!=b:
                            return False
                    else:
                        k,d=divmod(t-8,16)
                        x,y=setting[d//4],setting[d%4]
                        if law=='Mesh' and (x^y)!=bits[k]:
                            return False
                        if law=='Stop' and 2*x+y==forbid[k]:
                            return False
                return True
            price=[20-m if any(accepts(w,v) for v in product([0,1],repeat=4)) else f for w in words]
            if (law=='Reverse') or (law not in s.LAWS[:2] and flip):
                price=[20-j for j in price]
            self.assertEqual(s.site(g,law).prices(words),price)
            draw=Random(g+100000)
            self.assertEqual(s.replies(g,law,words),[int(draw.random()<j/20) for j in price])

    def test_dependencies(self):
        self.assertEqual(s.feasible([[9,14,16],[9,14],[14,16],[9,16]],False,[6]*5),[0,1,1,1])
        self.assertEqual(s.feasible([[1,3,9],[0,3,9],[1,2,9]],False,[7]*5),[0,1,1])
        self.assertEqual(s.feasible([[3,4],[0,1]],True,[15]*5),[0,0])
        self.assertEqual(s.feasible([[3,4]],False,[15]*5),[1])
        self.assertEqual(s.noisy([5,15],[.25,.75]),[0,0])
        self.assertEqual(s.tariff(s.START+[[9]*6]*30)['actions'],246)
        for w in ([8],[88],[True],[87],[0]*7):
            self.assertRaises(ValueError,s.validate,w)

    def test_draws(self):
        g=27945
        r=Random(g+200000)
        def new(index):
            n=r.randint(3,6) if index<128 else r.randint(7,10)
            a=[2*i+r.getrandbits(1) for i in r.sample(range(4),r.randint(0,2))]
            for _ in range(n-len(a)):
                k=r.randrange(5)
                i,j=r.sample(range(4),2)
                a.append(8+16*k+4*i+j)
            r.shuffle(a)
            return a
        initial=[]
        while len(initial)<256:
            w=new(len(initial))
            if w not in initial:
                initial.append(w)
        paid=set(map(tuple,initial[:2]+[initial[55]]))
        final=initial.copy()
        for j in (0,1,55):
            w=new(j)
            while w in final or tuple(w) in paid:
                w=new(j)
            final[j]=w
        self.assertEqual(s.goals(g,paid)[:3],(initial,[0,1,55],final))

    def test_head(self):
        z=[1,0,1,0,0,1]
        y=[1,0,1,0,1,1]
        expected=[]
        for a,b in s.HEADS:
            q=[Fraction(a,20),Fraction(b,20)]
            w=prod(q[j] if v else 1-q[j] for j,v in zip(z,y))
            expected.append((q,w))
        p=tuple(sum(w*q[i] for q,w in expected)/sum(w for q,w in expected) for i in (0,1))
        self.assertEqual(s.head(z,y),p)
        self.assertEqual(s.head(z,[1-i for i in y]),tuple(1-a for a in p))
        self.assertEqual(s.quality((Fraction(1,4),Fraction(3,4)),[0,1]*128,[5,15]*128),(1,1,1))

    def test_terminal(self):
        p=dict(initial=[0],nodes=[['input'],['gather',0,[j%2 for j in range(89)]],
                               ['write',0,1],['read',0]],out=3)
        program=vm.Interpreter(s.canonical(p).decode())
        self.assertEqual(program.run([[],[7],[3,4],[5,6,7]]),[0,1,0,1])
        for node in (['write',0,0],['select',0,1,1],['gather',0,[]]):
            v=dict(p,nodes=p['nodes']+[node])
            self.assertRaises(ValueError,vm.Interpreter,s.canonical(v).decode())
        self.assertRaises(ValueError,vm.Interpreter,s.canonical(dict(p,initial=[0]*33)).decode())


if __name__=='__main__':
    unittest.main()
