from project import project,inputs
from paths import *
from acquire import Session
from emit import emit
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from lab.graph import Program

def tests():
    r=np.random.default_rng(3751)
    n=0
    for i in range(28):
        a=project(550+i,'practice')
        init,more,test=inputs(550+i)
        truth=sum(int(v) for v,x in zip(BIT,M[PAIR]) if a(x)==2)
        ts=paths(truth)
        assert np.array_equal(value(ts,test),list(map(a,test)))
        vm=Program.load(emit(ts))
        for x in test:
            assert vm.run(x)[-1]==a(x)
            n+=1
        for k in (0,4,8,16):
            t=list(init)+more[:k]
            b=Belief([(x,a(x)) for x in t])
            assert b.lo&~truth==truth&~b.hi==0
            assert (value(b.sparse(),t)==b.y).all()
            for g in b.complete(b.weights(np.zeros(21)),[],r,8):
                assert np.array_equal(value(paths(g),t),b.y)
            alt=Belief([(x,a(x)) for x in t[:1]+t[:0:-1]])
            assert (b.lo,b.hi)==(alt.lo,alt.hi)
    print('exact D01 and oracle equivalence',n,'subset checks',28*4)
    # A pair with unknown ordering is present without changing past replies.
    # Show counterfactual intervention and an impossibility for a calibration.
    x=[0]*10
    tape=[(x,0)]+[(M[1<<i].tolist(),1) for i in range(7)]
    b=Belief(tape)
    assert b.lo==0 and b.hi==ALL
    a,c=paths(0),paths(1)
    assert np.array_equal(value(a,[x for x,_ in tape]),value(c,[x for x,_ in tape]))
    assert value(a,M[3])[0]==1 and value(c,M[3])[0]==2
    assert Program.load(emit(a)).run(M[3].tolist())[-1]==1
    assert Program.load(emit(c)).run(M[3].tolist())[-1]==2
    print('counterexample',a,c)
if __name__=='__main__':tests()
