"""Integration only, no task utility used. Check the trained writer and real read."""
import numpy as np
import json
from practice import lesson
from fork import writer
from exact import execute
from grow import compile_dag,fit
from lab.graph import Program
from grammar import words

def check(critic,seed):
    bank,y,_=lesson(seed)
    labels=y[:8].copy()
    ids=np.arange(8)
    tape=[]
    def read(a):
        assert a not in ids and a not in tape
        tape.append(a)
        return y[a]
    p,j,ix,lab=execute(bank,ids,labels,critic,read)
    # Recalculate every branch by an independently batched critic call.
    matrix=[]
    for a,_,k0,k1,_ in p.options:
        for v in [0,1]:
            matrix.append(bank.data(np.append(ids,a),np.append(labels,v))[0])
    actual=critic.predict(np.concatenate(matrix)).reshape(len(p.options),2,-1).argmax(2)
    assert np.array_equal(actual,np.array([o[2:4] for o in p.options]))
    assert tape==([] if p.offer is None else [p.offer])
    h=fit(bank.s[j:j+1],ix,lab)[0]
    vm=Program.load(compile_dag(bank.g,bank.expr,j,h).dump())
    assert all(vm.run(w)[-1]==h[s] for w,s in zip(words(bank.x),bank.s[j]))
    return dict(seed=seed,buy=tape,before=p.current,actual=j,checked=int(actual.size),
                predicted_reduction=p.expected,changes=int(np.sum(actual[:,0]!=actual[:,1])))

if __name__=='__main__':
    critic=writer()
    for seed in range(1200,1208):
        print(json.dumps(check(critic,seed)),flush=True)
