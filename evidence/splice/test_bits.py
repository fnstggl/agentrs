"""Validate the limited readout, collision floor and measured separators."""
from itertools import product
from unittest import TestCase
from lab.graph import Program
from .obscured import (artifact,draw,floor,majority,refit,witness,step,LAWS,A)


class Bits(TestCase):
    def test_shortest(self):
        for law in LAWS:
            for i in range(12):
                data=draw('check',law,i)[1]
                for n in (16,32):
                    rows=data[:n]
                    keys={w:y for w,y in rows}
                    found=set()
                    for u,v in product(keys,repeat=2):
                        if keys[u]!=keys[v]:
                            continue
                        for z in keys:
                            q=z[len(u):]
                            if q and u+q==z and keys[z]==0 and keys.get(v+q)==1:
                                found.add((len(q),len(u)+len(v),u,v,q))
                    self.assertEqual(witness(rows),min(found)[2:] if found else None)

    def test_floor(self):
        features=[0,1,1,2,2,0,0]
        for y in product(range(2),repeat=len(features)):
            best=min(sum(h[z]!=v for z,v in zip(features,y)) for h in product(range(2),repeat=3))
            self.assertEqual(floor(features,y),best)
            head=majority(3,features,y)
            self.assertEqual(sum(head[z]!=v for z,v in zip(features,y)),best)

    def test_frozen(self):
        table=[1,1,2,0,2,2,2,2,0]
        raw=artifact(table)
        rows=draw('check','copy',1)[1]
        goals=[w for w,y in rows]
        for n in [16,32]:
            head=majority(3,[step(table,w) for w,y in rows[:n]],[y for w,y in rows[:n]])
            self.assertEqual(refit(raw,rows[:n],goals),[head[step(table,w)] for w in goals])
            self.assertEqual(Program.load(raw).dump(),raw)
        self.assertEqual(majority(3,[0,0,1],[0,1,1]),[0,1,1])

    def test_reset(self):
        for law in LAWS:
            for i in range(7):
                h,rows,goals=draw('check',law,i)
                raw,head=h.reference()
                vm=Program.load(raw)
                for k in range(1,5):
                    for w in product(range(A),repeat=k):
                        self.assertEqual(head[vm.run(w)[-1]],h.ask(w))
