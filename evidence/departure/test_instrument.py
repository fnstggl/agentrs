"""Check active probes against an independent start-time recurrence."""
from itertools import accumulate,combinations
from random import Random
import unittest
if __package__:
    from .instrument import Instrument
else:
    from instrument import Instrument


def fixture(spec,lot):
    kind,order,blocked=spec
    arrivals=list(accumulate(j[0] for j in lot))
    def series(ids,waves):
        prev=finish=None
        out=[]
        for now,job in zip(waves,lot,strict=True):
            starts=[]
            for k,col in enumerate(ids):
                if prev is not None:
                    now=max(now,finish[k])
                    if k in blocked:
                        now=max(now,prev[k+1])
                starts.append(now)
                now+=job[col+1]
            out.append(now)
            prev=starts
            finish=[t+job[j+1] for t,j in zip(starts,ids,strict=True)]
        return out
    if kind=="join":
        a,b=series(order[:4],arrivals),series(order[4:8],arrivals)
        return series(order[8:],list(map(max,a,b)))
    return series(order,arrivals)


def history(spec,sign=1,n=16):
    x,y=[],[]
    agent=Instrument()
    for k in range(n):
        if k<2:
            lot=[[72]+[6*int(i==6*k+j) for i in range(12)] for j in range(6)]
        else:
            lot=agent.next(x,y)
        x.append(lot)
        y.append([sign*v for v in fixture(spec,lot)])
    return x,y


class Probes(unittest.TestCase):
    def check(self,spec,n,sign=1):
        x,y=history(spec,sign,n)
        inferred,bill=Instrument().fit(x,y)
        canonical=spec
        kind,line,_=spec
        if kind=="join" and line[0]>line[4]:
            canonical=["join",line[4:8]+line[:4]+line[8:],[]]
        self.assertEqual(inferred,canonical)
        self.assertTrue(bill["identified"])
        self.assertEqual(bill["classes"],1)
        self.assertEqual(bill["models"],1+int(kind=="join"))
        self.assertEqual(bill["sign"],sign)
        self.assertEqual(bill["inputs"],6*n*13)
        self.assertEqual(bill["filler_jobs"],6*n-48-(3 if kind=="join" else 33))
        return x,y

    def test_all_handoff_sets(self):
        rng=Random(9239703)
        for mask in combinations(range(11),4):
            line=rng.sample(range(12),12)
            self.check(["block",line,list(mask)],14,rng.choice([-1,1]))

    def test_all_wings(self):
        rng=Random(9239704)
        base=rng.sample(range(12),12)
        for pattern in range(16):
            line=base.copy()
            for j in range(4):
                if pattern>>j&1:line[j],line[4+j]=line[4+j],line[j]
            spec=["join",line,[]]
            x,y=self.check(spec,9,sign=-1)
            alt=["join",line[4:8]+line[:4]+line[8:],[]]
            self.assertEqual(history(alt,-1,9),(x,y))
            self.assertEqual(Instrument().fit(x[:8],y[:8])[1]["models"],16)

    def test_sealed_and_fresh(self):
        r=Random(9239705)
        for i in range(8):
            line=r.sample(range(12),12)
            for kind in ("serial","join","block"):
                b=sorted(r.sample(range(11),4)) if kind=="block" else []
                spec=[kind,line,b]
                x,y=self.check(spec,32,r.choice([-1,1]))
                before=Instrument().fit(x[:16],y[:16])[0]
                self.assertEqual(before,Instrument().fit(x,y)[0])
                for _ in range(3):
                    lot=[[r.randrange(7) for j in range(13)] for i in range(8)]
                    self.assertEqual(fixture(before,lot),fixture(spec,lot))

    def test_public_port(self):
        from departure.host import port, initial, simulate
        rng=Random(93109012)
        agent=Instrument()
        cases=[("block",list(c)) for c in combinations(range(11),4)]
        cases.extend([("join",[])]*50+[("serial",[])]*50)
        for law,blocks in cases:
            spec=[law,rng.sample(range(12),12),blocks]
            sign=rng.choice([-1,1])
            ask=port((spec,sign))
            x,y=[],[]
            for k in range(16):
                lot=initial(k) if k<2 else agent.next(x,y)
                y.append(ask(lot))
                x.append(lot)
            inferred,bill=agent.fit(x,y)
            self.assertEqual(bill["sign"],sign)
            self.assertTrue(bill["identified"])
            for _ in range(2):
                lot=[[rng.randrange(7) for _ in range(13)] for _ in range(8)]
                self.assertEqual(simulate((spec,sign),lot),simulate((inferred,sign),lot))

    def test_alias_and_rejection(self):
        spec=["serial",list(range(12)),[]]
        x,y=self.check(spec,16)
        for n,count in [(8,331),(9,127),(10,36),(11,6),(12,1)]:
            self.assertEqual(Instrument().fit(x[:n],y[:n])[1]["models"],count)
        y[-1][-1]+=1
        with self.assertRaises(ValueError):Instrument().fit(x,y)
        x[3][2][2]=2
        with self.assertRaises(ValueError):Instrument().fit(x,y)


if __name__=="__main__":
    unittest.main()
