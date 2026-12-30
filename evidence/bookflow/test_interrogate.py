"""Deterministic role-level regressions. The tests have no data or host dependency."""
from itertools import permutations
import unittest
if __package__:
    from . import interrogate as p
else:
    import interrogate as p


class Probe(unittest.TestCase):
    def test_both_head_states(self):
        cases=[('keep',),('invert',)]+[('wire',j) for j in p.FLAGS]+[
            ('status',7,3,5,0,2,1,7),('status',3,2,7,1,4,7,1),
            ('balance',7,5,1,2,6,1,5,7,2),('balance',2,7,3,6,0,7,2,4,1)]
        for spec in cases:
            with self.subTest(kind=spec[0]):
                replies=set()
                issued=[]
                def ask(tape):
                    self.assertEqual(len(tape),12)
                    self.assertTrue(all(len(row)==16 for row in tape))
                    issued.append(tape)
                    y=p.literal(spec,tape)
                    replies.update(y)
                    return y
                self.assertEqual(p.identify(ask),spec)
                self.assertEqual(replies,{0,1})
                self.assertEqual({x[8] for t in issued for x in t},{0,1})
                self.assertEqual(len(issued),{'balance':6,'status':5}.get(spec[0],2))

    def test_commissioning_image(self):
        # A third constant-handle tape isolates u after the first two when needed.
        catalog={}
        def record(key,spec):
            first=p.literal(spec,p.initial())
            z=p.coarse(first)
            second=p.literal(spec,p.refine(z))
            found=p.classify(z,second)
            if found['kind']=='balance':
                probe=p.tape(p.accounting(dict(found,b=1))[:3])
                last=p.literal(spec,probe)
            else:
                last=[]
            sig=tuple(first+second+last)
            self.assertEqual(catalog.setdefault(sig,key),key)
        for tag in ('keep','invert'):
            record((tag,),(tag,))
        for v in p.FLAGS:
            record(('wire',v),('wire',v))
        for f,g,w in permutations(p.FLAGS,3):
            record(('status',g,w),('status',0,1,2,3,f,g,w))
        for f,g,w,u in permutations(p.FLAGS,4):
            record(('balance',g,w,u),('balance',0,1,2,3,4,f,g,w,u))
        self.assertEqual(len(catalog),261)

    def test_inert_link_while_coding(self):
        # Position 7 receives a pulse before u is known. It can only write 0 -> 0.
        spec=('balance',3,5,2,6,1,7,2,4,1)
        z=dict(kind='balance',q=3,b=6,g=2,w=4)
        raw=p.accounting(z)
        self.assertTrue(any(v[15] for v in raw[:3]))
        muted=[x[:15]+[0] for x in raw]
        y=p.literal(spec,raw)
        self.assertEqual(y,p.literal(spec,muted))
        self.assertEqual(p.read_accounting(z,y),dict(z,u=1,c=1))

    def test_last_candidate_and_read_before_write(self):
        z=dict(kind='status',q=0,b=1,w=2,g=3)
        # Both directions include the immediate neighboring role. Reading an
        # overlapping link row after its own write would shift the first fall.
        for put,dest in ((2,3),(3,2),(7,2),(2,7)):
            spec=('status',0,put,dest,1,6,3,2)
            y=p.literal(spec,p.links(z))
            self.assertEqual(p.read_links(z,y),dict(z,p=put,a=dest))

    def test_swap_and_blindness(self):
        for tags in [('status',2,0,7,1,3,5,2),('balance',2,0,7,1,3,4,5,2,7)]:
            twin=list(tags)
            twin[2],twin[4]=twin[4],twin[2]
            demo=p.twin_witness(0,5,2)
            self.assertEqual([x[8] for x in demo],[0]*12)
            self.assertEqual([p.literal(s,demo)[:3] for s in (tags,twin)],[[0,1,0],[0,0,1]])
            blind=p.blind(5,2)
            self.assertEqual(p.literal(tags,blind),p.literal(twin,blind))
            self.assertEqual(len(set(zip(*(x[:8] for x in blind)))),8)


if __name__=='__main__':
    unittest.main()
