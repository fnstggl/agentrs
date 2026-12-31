import unittest
from .records import read,FIRST
from .service import open_client,serve
from .editor import library


class Service(unittest.TestCase):
    def test_no_future(self):
        t=read('buy-uniform')[FIRST,'Motion']
        x,y=t['x'],t['y']
        a=open_client(FIRST,'incremental')
        for n in (4,8,16,32):
            v=serve(a,x[:n],y[:n])
            self.assertEqual(v['graph']['sp'],library(x[:n],y[:n])[0])
            self.assertLess(v['kept'],8*1024**2)
        with self.assertRaisesRegex(ValueError,'prefix'):
            serve(a,x,y)

    def test_erasure(self):
        t=read('buy-design')[FIRST,'Window']
        a,b=(open_client(FIRST,m) for m in ('retain','erase'))
        f,g=[serve(c,t['x'][:4],t['y'][:4]) for c in (a,b)]
        self.assertEqual(f['graph'],g['graph'])
        self.assertIsNone(b['packet'])
        a['packet']=None
        self.assertEqual(serve(a,t['x'][:8],t['y'][:8])['log'],
                         serve(b,t['x'][:8],t['y'][:8])['log'])
