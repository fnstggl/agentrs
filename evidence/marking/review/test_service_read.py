"""Cumulative loss, prefix comparison and cache identity fixtures."""
import os
from pathlib import Path
import unittest
import numpy as np
if __package__:
    from . import service_read as s
else:
    import service_read as s


class Service(unittest.TestCase):
    def test_cached_prefix(self):
        rng=np.random.default_rng(98654)
        errors=rng.integers(9,size=(s.B,32),dtype=np.uint8)
        exact=errors.sum(1,dtype='i4')
        for n in (8,12,16):
            old=errors[:,:n].sum(1,dtype='u1')
            self.assertTrue(np.array_equal(s.suffix(errors,n,old.tobytes()),exact))
            old[-1]^=1
            with self.assertRaises(ValueError):
                s.suffix(errors,n,old.tobytes())

    def test_native_padding(self):
        fn=s.native(Path(os.environ.get('LOSS_LIB','work/.cache/marking/loss.so')))
        x=np.random.default_rng(76251).integers(4096,size=(32,8))
        x[:2]=s.a.OPEN
        y=s.a.marks((0,*range(9)),x).astype('u1')^1
        status={}
        for n in (8,12,16,32):
            p=s.sites.Prefix(x[:n],y[:n])
            self.assertTrue(len(p.rows)>0)
            s.keep_orders(status,p,n)
            terms,truth=s.padded(p.bank),s.padded(p.y)
            for pos in range(3):
                record=s.fragments(p,pos)
                for start in range(0,n,4):
                    s.check_native(fn,record,terms,truth,n,start)
        self.assertEqual(status['n'],32)

    def test_order_cache_corruption(self):
        x=np.zeros((32,8),int)
        x[1]=4095
        v=s.sites.Prefix(x,x&1)
        with self.assertRaises(ValueError):
            s.keep_orders({'n':8,'v':bytes(96),'z':bytes(8)},v,32)

    def test_repack_deduplication(self):
        q=dict(prefix='digest',code=[1,2,3,5],loss=0,cache=[0],wire=10,
               offers=[dict(code=[1,2,3,5],loss=0)],rank=None,seals=[],delivery='d',
               program={'tree':1,'compact':{'initial':[]}})
        u=s.body(q)
        self.assertIs(u['offers'][0]['code'],u['code'])
        self.assertEqual(q,u)


if __name__=='__main__':
    unittest.main()
