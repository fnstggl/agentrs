"""D01 and arithmetic challenges for the coating reader."""
from fractions import Fraction as F
from random import Random
import json
import unittest
if __package__:
    from . import check_meter as c
else:
    import check_meter as c


class TestMeter(unittest.TestCase):
    def test_state_and_reset(self):
        delayed=c.canonical(dict(nodes=[['input'],['write',0,0],['read',0]],initial=[5],out=2))
        for _ in range(2):
            self.assertEqual(c.execute(delayed,[1,2,3]),[5,1,2])
        self.assertEqual(c.execute(c.assemble('Offset'),[0,0,0,1,1,0]),[17,17,17,34,34,51])

    def test_resource_limits(self):
        raw=c.assemble('Double',range(17))
        self.assertEqual(c.decode(raw)[-1]['nodes'],256)
        triple=[['input'],['write',0,0],['write',0,0]]
        bad=[
            dict(nodes=triple,initial=[0],out=0),
            dict(nodes=[['input'],['compare',0,0]],initial=[],out=1),
            dict(nodes=[['input'],['read',33]],initial=[0]*34,out=0),
            dict(nodes=[['input']]+[['gather',0,[0]*16384]]*4,initial=[],out=0),
            dict(nodes=[['input'],['gather',0,[1]*16385]],initial=[],out=0),
        ]
        body=json.loads(raw)
        body['nodes'].append(['input'])
        for t in bad+[body]:
            with self.assertRaises(ValueError):
                c.decode(c.canonical(t))
        for token in (-1,64):
            with self.assertRaises(ValueError):
                c.execute(raw,[token])
        overflow=c.canonical(dict(initial=[],nodes=[['input'],['affine',0,2,0]],out=1))
        with self.assertRaises(ValueError):
            c.execute(overflow,[2**30])

    def test_wrapped_deposits(self):
        r=Random(1978)
        tile=r.sample(range(64),17)
        for word in [[0]*12,[63,7,56,0]*3,[r.randrange(64) for _ in range(12)]]:
            board=[0]*64
            simple=[]
            double=[]
            for i in word:
                for p in tile:
                    y=((i//8)+(p//8))%8
                    x=((i%8)+(p%8))%8
                    board[8*y+x]+=1
                simple.append(sum(n>0 for n in board))
                double.append(sum(min(2,n) for n in board))
            for law,expected in [('Single',simple),('Double',double)]:
                self.assertEqual(c.execute(c.assemble(law,tile),word),expected)
                self.assertEqual(c.trace(law,tile,word),expected)

    def test_witness(self):
        for g in range(71500,71508):
            item=c.alternate(g)
            tile,a,b,s=c.stamp(g,'Double')
            for k in ('Single','Double'):
                out=[]
                for t in (tile,list(map(c.negate,tile))):
                    v=c.execute(c.assemble(k,t),item['triple']*3)[-1]
                    out.append(c.value(v,a,b,s))
                self.assertEqual(item['nine'][k],out)

    def test_calibration(self):
        self.assertEqual(c.fit([17,17],[29,29]),(F(1,10),F(17,10)))
        self.assertEqual(c.fit([2,4],[-5,-9]),(1,2))
        self.assertEqual(c.predict([1,2,3],(F(1,2),-1),1),[0,0,0])
        self.assertEqual(c.predict([1,2],c.fit([],[]),-1),[-9,-11])
        self.assertEqual(c.scales()['gap'],13)
        with self.assertRaises(ValueError):
            c.bill([[0]*7])
        with self.assertRaises(ValueError):
            c.bill([[True]])


if __name__=='__main__':
    unittest.main()
