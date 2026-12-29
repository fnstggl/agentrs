import json
import unittest
from dataclasses import replace
import numpy as np
from lab.schema import Goal, View, Decision, Step, Bill, load, dump


def initial(k):
    return View(((37,(0,)),(51,(0,)),(94,(1,))),Goal(94,0),
                ((0,(37,)),(0,(51,)),(1,()),(2,())),(5,5,30,0),k)


def event(v,idx):
    return Step(v,Decision(v.legal[idx],((.5,.25,.9),)*4),replace(v,remaining=v.remaining-1,**(dict(legal=(),prices=()) if v.remaining==1 else {})),
                v.prices[idx],v.remaining==1)


class Schema(unittest.TestCase):
    def test_replay_unequal_lengths(self):
        for n in (1,3,12):
            v=initial(n)
            for k in range(n):
                row=event(v,k%4)
                self.assertEqual(load(dump(row),Step),row)
                self.assertEqual(load(dump(row.decision),Decision),row.decision)
                self.assertEqual(load(dump(v),View),v)
                v=row.post
            self.assertTrue(row.terminal)
        padded,mask=initial(1).padded(8,2)
        self.assertEqual((len(padded),sum(mask)),(8,4))
        self.assertEqual(padded[1],(0,51,-1))
        with self.assertRaises(ValueError):initial(1).padded(1,1)

    def test_data_only(self):
        v=initial(2)
        for bad in (np.array([1]), [1], (float('nan'),), (True,), ('board-1',)):
            with self.assertRaises(ValueError):replace(v,items=((94,bad),))
        for key in ('seed','future','file','truth','id','post','alternatives'):
            for record in (v,event(v,0).decision):
                r=json.loads(dump(record))
                r['payload'][key]='secret'
                with self.assertRaises(ValueError):load(json.dumps(r),type(record))
        for handle in ('file-3.txt',-1,True,0.1,2**31):
            with self.assertRaises(ValueError):Goal(handle,1)
        with self.assertRaises(ValueError):replace(v,prices=())
        with self.assertRaises(ValueError):load(dump(v).replace('"version":1','"version":2'),View)
        with self.assertRaises(ValueError):load(dump(v).replace('"target":0','"target":1,"target":0'),View)

    def test_billing_and_legality(self):
        v=initial(2)
        s=event(v,0)
        for bad in (dict(paid=-1),dict(paid=0),dict(paid=True),dict(post=v),
                    dict(decision=replace(s.decision,command=(0,(94,)))),
                    dict(decision=replace(s.decision,forecasts=((.2,),)))):
            with self.assertRaises(ValueError):replace(s,**bad)
        with self.assertRaises(ValueError):Bill(steps=-1)
        with self.assertRaises(ValueError):replace(s.decision,forecasts=((1.1,),)*4)
        r=json.loads(dump(s))
        del r['payload']['paid']
        with self.assertRaises(ValueError):load(json.dumps(r),Step)
