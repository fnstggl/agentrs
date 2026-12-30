import random,json
import numpy as np
from grammar import *
from lab.integer_batch import run
from induction import Search

def check():
    rng=np.random.default_rng(72)
    counted=0
    for d in (4,13):
        x=rng.integers(31,size=(72,d))
        y=rng.integers(3,size=72)
        inp=words(x)
        idx=np.arange(16)
        s=Search(x,55,mode='plain')
        for j in range(8):
            s.advance(idx,y[idx])
            for c in s.live:
                g=export(c,s.memory[c],idx,y[idx],d)
                labels=head(apply(g,x),idx,y[idx])
                for lbl in [None,labels]:
                    p=Program.load(compile_graph(g,lbl).dump())
                    out=run(p,inp)[:,-1]
                    expected=apply(json.loads(json.dumps(g)),x)
                    if lbl is not None:expected=labels[expected]
                    assert np.array_equal(out,expected)
                    assert [p.run(w)[-1] for w in inp[:3]]==list(out[:3])
                    counted+=len(out)
    print('typed predictions',counted)
if __name__=='__main__':check()
