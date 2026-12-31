"""Small exhaustive reductions for column-based inversion."""
from itertools import product
import unittest

if __package__:
    from . import rival as r, rival_examples as e, rival_limit as limit
else:
    import rival as r, rival_examples as e, rival_limit as limit


class Column(unittest.TestCase):
    def test_collision_and_alias(self):
        rows=[[1,1]+[0]*5,[-1,1]+[0]*5]+[[0]*7 for _ in range(4)]
        q=[0,0,0,1,2,2]
        self.assertEqual([e.observed(m,rows,q) for m in (0,1,2)],[3,2,1])
        # Three treatments of the collision, followed by an occupying zero.
        for m in (0,1,2):
            for add in range(4):
                v=[0]*(3-add)+[1]+[0]*add+[2,2]
                self.assertEqual(e.observed(m,rows,v),r._raw([m,rows],v))
        idle=[[0]*7 for _ in range(6)]
        jam=[[1]*7,[-1]*7]+idle[2:]
        for p in range(13):
            for seq in ([0],[3],[1,2,5,7,0],[7]*11):
                self.assertEqual(e.observed(1,jam,seq+[p]),e.observed(1,idle,seq+[p]))

    def test_single_column_counts(self):
        self.assertEqual(limit.bound(0)['single_column_classes'],729)
        self.assertEqual(limit.bound(1)['single_column_classes'],577)
        self.assertEqual(limit.bound(2)['single_column_classes'],729)

    def test_triangle(self):
        # Three partially known columns with a cycle of pair constraints.
        a=e.synthetic(398171)
        unary=[[k]*d+[0]*(5-d)+[p] for k in (1,2,3) for d,p in
               ((1,0),(2,2),(3,5),(4,1),(5,7),(2,11),(5,4))]
        dual=[[i,j,i,0,j,p] for i,j in ((1,2),(2,3),(3,1)) for p in (0,4,8)]
        x=r.OPEN+unary+dual
        y=[(e.observed(2,a,q)+4)%7 for q in x]
        spec,info=r.solve(x,y)
        self.assertIsNotNone(spec)
        self.assertEqual(info['medoid_hits'],32)
        self.assertTrue(all(info['eliminated']))
        domains=list(product((-1,0,1),repeat=6))
        for m in (0,1,2):
            feasible=[]
            for k in (1,2,3):
                options=[]
                for col in domains:
                    rows=[[z]*7 for z in col]
                    if all((4+e.observed(m,rows,q))%7==v for q,v in zip(x,y) if q[0]==k and
                           len(set(q[:5])-{0})==1):
                        options.append(col)
                feasible.append(options)
            ways=0
            for p1,p2,p3 in product(*feasible):
                data=[[a,b,c]+[0]*4 for a,b,c in zip(p1,p2,p3)]
                ways+=all((4+e.observed(m,data,q))%7==v for q,v in zip(dual,y[-9:]))
            self.assertEqual(info['masses'][m],ways*729**4)

    def test_unsupported(self):
        x=r.OPEN+[[1,2,3,0,0,4]]*14
        y=[(e.observed(0,e.synthetic(153820),q)+3)%7 for q in x]
        self.assertIsNone(r.solve(x,y)[0])
        y[0]=-1
        with self.assertRaises(ValueError):
            r.solve(x,y)


if __name__=='__main__':
    unittest.main()
