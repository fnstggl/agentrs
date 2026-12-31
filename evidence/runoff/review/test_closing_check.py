"""Challenge the closing audit with altered public evidence."""
from collections import Counter,defaultdict
from copy import deepcopy
from pathlib import Path
import unittest

if __package__:
    from . import closing_check as c
else:
    import closing_check as c


class TestClosing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows,_=c.archive(Path('runoff/closing'))
        cls.src,_=c.archive(Path('runoff/composition'))
        cls.edge,cls.base=c.edge_table()

    def row(self,i):
        return [deepcopy(c.member(self.rows,i,t,c.ORDER[i])) for t in c.PHASES]

    def test_split(self):
        r,v,_=self.row(0)
        def accept(x):
            c.revision(r,x,self.edge,self.base,Counter(),Counter())
        accept(v)
        v['locks']['revision']['codes'].reverse()
        with self.assertRaises(ValueError):
            accept(v)

    def test_fragment(self):
        r,v,_=self.row(64)
        ix=c.ORDER[64]
        m,_=c.identify(ix)
        def accept(x):
            c.transmission(ix,m,r,x,self.edge,self.base,self.src,Counter(),Counter())
        accept(v)
        for key in ('assignment','fragment','which','tested'):
            z=deepcopy(v)
            z['locks']['wrong'][key]=None
            with self.assertRaises(ValueError):
                accept(z)
        v['packet']+=' '
        with self.assertRaises(ValueError):
            accept(v)

    def test_fits(self):
        r,v,q=self.row(0)
        ix=c.ORDER[0]
        m,g=c.identify(ix)
        choices=dict(v['locks'],early=v['checkpoint']['early'])
        q['rows']['frozen']['predictions']=None
        with self.assertRaises(ValueError):
            c.grade(ix,m,g,r,choices,q,Counter())
        r['neutral']['bill']['replies']=16
        with self.assertRaises(ValueError):
            c.validate_tapes(ix,r,m,g,defaultdict(Counter))


if __name__=='__main__':
    unittest.main()
