"""Small counterexamples and consistency checks for local service updates."""
import json
from pathlib import Path
import unittest
from collections import Counter
if __package__:
    from . import service_read as s
else:
    import service_read as s


class TestService(unittest.TestCase):
    def test_retained_order_and_duplicates(self):
        p=[[i] for i in range(9)]+[[6]]
        scores=[1]*9+[3]
        self.assertEqual(s.retained(p,[1]*10,scores),[[6],[0],[1],[2],[3],[4],[5],[7]])
        self.assertEqual(s.retained(p,[1]*10,[0]*10),p[:8])

    def test_new_timing(self):
        # A first-tick success is irreversible evidence against the delay.
        x=list(s.c.OPEN)
        spec=[1,list(range(30))]
        for j in (0,2):
            path=sum(1<<(6*layer+j) for layer in range(5))
            x.append([0,path]+[0]*6)
        y=s.c.feature(spec,x).tolist()
        before,mem,work=s.incremental(x,y,{})
        self.assertFalse(work['cached'])
        self.assertEqual(before['spec'][0],4)
        self.assertFalse(mem['instant'])
        x+=[[s.c.FULL]*8,[1]*8]
        y=s.c.feature(spec,x).tolist()
        after,mem,work=s.incremental(x,y,mem)
        self.assertTrue(mem['instant'])
        self.assertFalse(work['cached'])
        self.assertEqual(after['spec'],[4,[[0]*30,[1]*30,[14]]])
        self.assertTrue(s.incremental(x,y,mem)[2]['cached'])

    def test_signed_first_contact(self):
        x=s.c.OPEN
        y=[[1]*8,[1]*8]
        for method in ('incremental','fresh','memo','early'):
            result,_,_=s.choose(method,x,y,{},None,None,{},Counter())
            self.assertEqual(result['spec'],[0,[8]])
        item,old,_=s.choose('memo',x,y,{},None,None,{},Counter())
        cached=s.choose('memo',x,y,old,None,None,{},Counter())
        self.assertEqual(cached,(item,old,dict(cached=True)))

    def test_summary(self):
        data=json.loads(Path(__file__).with_name('service_read.json').read_bytes())
        self.assertEqual(data['stats']['grades'],40*sum(map(len,s.REQUESTS.values())))
        self.assertEqual(data['stats']['choices'],data['stats']['grades'])
        for status in ('all','changed','controls'):
            rows=data[status]['series']
            self.assertEqual(rows['fresh']['requests']['32']['hits'],
                             rows['final']['requests']['32']['hits'])
            self.assertEqual(rows['erase']['requests']['32']['max_saved'],2)


if __name__=='__main__':
    unittest.main()
