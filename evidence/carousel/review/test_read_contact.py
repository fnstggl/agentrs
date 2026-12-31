"""Contact reader checks on small artificial programs."""
import json
import unittest

import numpy as np
if __package__:
    from . import read_contact as r
else:
    import read_contact as r


class ReadContact(unittest.TestCase):
    def test_complete_inventory(self):
        self.assertEqual(len(set(r.OPTIONS)),451)
        self.assertEqual(r.OPTIONS[31],(1,3))
        self.assertEqual(r.OPTIONS[-1],(28,30))
        # Mixed contacts, held cycles, free movers and cyclic wraparound.
        gen=np.random.default_rng(175663)
        rows=gen.integers(-1,2,size=(6,7)).tolist()
        words=[[0]*5+[9],[7,1,3,5,5,12],[1,2,3,4,3,3],[2,1,0,1,0,2]]
        expected=r.physical(rows,words)
        for j,links in enumerate(r.OPTIONS):
            form=r.canonical([links,rows])
            live=r.serialize(form)
            self.assertEqual(r.sessions(live['raw'],words).tolist(),expected[j].tolist())
        self.assertGreater(len(np.unique(expected,axis=0)),1)

    def test_mixed_and_edits(self):
        # Contact of movers 0 and 1. Tick two brings 1 and 2 together.
        rows=[[1,0,1,0,0,0,0],[-1,1,1,0,0,0,0],[0,-1,-1,0,0,0,0]]+[[0]*7]*3
        words=[[0,1,2,3,3,p] for p in range(13)]
        options=[(0,0),(1,12),(2,11)]
        expected=r.physical(rows,words,options)
        for index,edges in enumerate(options[1:],1):
            schema=r.canonical([edges,rows])
            live=r.serialize(schema)
            cut=r.serialize(schema,'cut')
            sham=r.serialize(schema,'sham')
            for k in ('nodes','charge','cells'):
                self.assertEqual(live[k],cut[k])
            self.assertEqual(r.sessions(cut['raw'],words).tolist(),expected[0].tolist())
            self.assertEqual(r.sessions(sham['raw'],words).tolist(),expected[index].tolist())
            self.assertFalse(np.array_equal(expected[0],expected[index]))
            falsified=dict(cut,spec=json.loads(schema),sha=live['sha'])
            with self.assertRaises(ValueError):
                r.verify_graph('cut',json.loads(schema),falsified)

    def test_offset_and_terms(self):
        raw=np.array([[1,2,3,4],[6,0,2,3]],dtype='i1')
        y=[1,2,4,5]
        head,shifted=r.refit(raw,y)
        self.assertEqual(head.tolist(),[0,2])
        self.assertEqual(shifted.tolist(),[[1,2,3,4],[1,2,4,5]])
        a=np.tile(shifted[0],(451,1))
        a[1]=a[3]=a[31]=shifted[1]
        f=r.features(a,y)
        self.assertEqual(f[31,:4].tolist(),[1,.5,1,.5])
        self.assertEqual(f[31,[8,9,12,13,17,18,19,20]].tolist(),[2,0,1,1,.5,0,.5,-.5])
        self.assertEqual(f[31,21:27].tolist(),f[31,[3,5,10,13,19,20]].tolist())
        self.assertFalse(f[31,27:].any())

    def test_literal(self):
        x=[[0]*5+[i] for i in (0,9)]*8
        y=[3,2]*8
        # No practice state is available for this artificial group.
        bind=r.nominate(99,r.BASE,x,y)
        self.assertTrue(all(row.get('index')==0 for m,row in bind.items() if m!='stationary'))
        with self.assertRaises(ValueError):
            r.nominate(99,[[0]*7]*6,x,y)


if __name__=='__main__':
    unittest.main()
