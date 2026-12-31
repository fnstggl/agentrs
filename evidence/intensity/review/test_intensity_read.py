"""Mutation and edge checks on the independent readers."""
from collections import Counter
import json
import unittest
import numpy as np
if __package__:
    from . import intensity_math as m,intensity_buy_read as buy,intensity_grade_read as score
else:
    import intensity_math as m,intensity_buy_read as buy,intensity_grade_read as score


def released(sp,edit=None):
    layout=m.layout(sp,edit)
    raw=m.canonical(layout)
    work=sum(1+(len(q[2]) if q[0]=='gather' else 0) for q in layout['nodes'])
    return dict(sp=sp,raw=raw.decode(),sha=m.sha(raw),nodes=len(layout['nodes']),
                cells=len(layout['initial']),work=work)


class Intensity(unittest.TestCase):
    def test_full_frame_range(self):
        word=np.arange(4097)[:,None]
        low,high=m.packet(word).T
        np.testing.assert_array_equal(word.ravel(),np.where(low>0,(high-66)*64+low,0))
        np.testing.assert_array_equal(m.packet([[0,1,4096]]),[[0,65,1,66,64,129]])
        x=np.hstack([word,4097-word]) # replace the silent row's complement
        x[0,1]=0
        x=np.hstack([x,x,x])
        sp=[[2,1,[8]*12],[3,2,[8]*12]]
        for mode in (None,'cut','sham'):
            graph=m.validate(released(sp,mode),mode)
            z=m.execute(graph,x)
            np.testing.assert_array_equal(z,m.emissions(m.effective(sp,mode),x))
            self.assertEqual(int(z.max()),36864)
        with self.assertRaises(ValueError):
            m.packet([[4097]])

    def test_second_cut_and_reset(self):
        sp=[[0,0,[1]*12],[1,1,[2]*12]]
        x=np.array([[4096,0,0],[0,0,0]])
        for op in (None,'cut','sham'):
            result=m.execute(m.layout(sp,op),x)
            self.assertEqual(result[0,1,1],0 if op=='cut' else 576)
            self.assertEqual(int(result[1].sum()),0)

    def test_reseal_is_insufficient(self):
        packet=released(m.BASE)
        layout=json.loads(packet['raw'])
        layout['initial'][0]=1
        mutated=m.canonical(layout)
        with self.assertRaises(ValueError):
            m.validate(dict(packet,sha=m.sha(mutated),raw=mutated.decode()))
        with self.assertRaises(ValueError):
            m.validate(dict(packet,work=packet['work']-1))

    def test_motion_alias(self):
        v=[1]*12
        wi=[[1,1,v],[1,2,v]]
        mo=[[2,1,v],[3,2,v]]
        self.assertTrue(np.array_equal(m.emissions(wi,[[1,0,0]]),m.emissions(mo,[[1,0,0]])))
        self.assertNotEqual(m.emissions(wi,[[1,1]])[0,1,0],m.emissions(mo,[[1,1]])[0,1,0])
        self.assertEqual(score.fixed_ceiling(np.zeros(3),np.array([0,320,321])),2)

    def test_minimum_norm(self):
        f=np.tile(np.arange(4)[:,None],(1,2)).reshape(1,4,2)
        fit,_=score.refit(f,[1,5,9,13],Counter())
        np.testing.assert_allclose(fit['h'],[1,2,2])

    def test_order_mutation(self):
        x=m.OPEN+m.generator(10535).integers(1,4097,(30,8)).tolist()
        buy.orders('uniform',np.asarray(x),None,[])
        x[5][2]=0
        with self.assertRaises(ValueError):
            buy.orders('uniform',np.asarray(x),None,[])

    def test_cap_equality(self):
        self.assertTrue(m.fee(dict(cpu=5.,wall=5.,kib=524288)))
        self.assertFalse(m.fee(dict(cpu=5.0001,wall=5.,kib=524288)))
        self.assertFalse(m.fee(dict(cpu=5.,wall=5.,kib=524289)))

class LiveMutations(unittest.TestCase):
    def test_resealed_noise(self):
        g=790341
        x=m.OPEN+m.generator(10535).integers(1,4097,(30,8)).tolist()
        y=(m.expected(*m.device(g,'Motion'),x)+160*m.generator(g+1000000).standard_normal((32,8))).tolist()
        fee=dict(cpu=0.,wall=0.,kib=1)
        for i in range(2):
            seals=[m.sha([x[:j+1],y[:j]]) for j in range(32)]
            transcript=dict(x=x,y=y,log=[],sha=m.sha([x,y]),seals=seals)
            record=dict(g=g,k='Motion',**transcript,ok=True,cost=fee,bill=m.price(32))
            replay=dict(actions=0,cost=fee,sha=transcript['sha'],seal=m.sha(transcript))
            if i:
                with self.assertRaisesRegex(ValueError,'response'):
                    buy.paid('uniform',record,replay)
            else:
                buy.paid('uniform',record,replay)
                y[3][4]+=1

    def test_incorrect_hit_mask(self):
        f=np.zeros((128,16,2),np.int64)
        gold=np.zeros((128,16))
        z=released(m.BASE)
        c=dict(cpu=.01,wall=.01,kib=6500)
        z['cost']=c
        t=dict(x=[[0]*8]*16,y=[[0.]*8]*16,ok=True)
        row=dict(head=dict(sse=0.,h=[0.,0.,0.],rows=128),hits=2048,mae=0.,first=1024,
                 tail=1024,ok=True,q=1.,mask='ff'*256,artifact=z['sha'],fee=c,execution=c,
                 prediction=m.sha(gold.tobytes()),feature=m.sha(f.astype('<i4').tobytes()),
                 prefix=m.sha([t['x'],t['y']]))
        train=f[:16,:8]
        score.quality(t,z,row,16,train,f,gold,Counter())
        with self.assertRaisesRegex(ValueError,'outcome'):
            score.quality(t,z,dict(row,mask='00'*256),16,train,f,gold,Counter())
