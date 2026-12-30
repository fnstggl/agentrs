"""Property tests only. The challenger never sees the host's transition table."""
from .distinguish import Learner,short_first,circuit,Program
from itertools import product
from collections import Counter
import json

def author(edges,outputs):
    def ask(event):
        word=event[0]
        s=0
        for a in word[:-1]:s=edges[s][a]
        return outputs[s][word[-1]]
    return ask

def compare(raw,edges,outputs):
    vm=Program.load(raw)
    queue=[(vm.initial,0,())]
    seen=set()
    for state,s,w in queue:
        if (state,s) in seen:continue
        seen.add((state,s))
        for a,n in enumerate(edges[s]):
            nxt,value=vm.step(state,a)
            if value!=outputs[s][a]:return w+(a,)
            queue.append((nxt,n,w+(a,)))
    return None

def check(m,e,o):
    assert m.valid()
    assert compare(m.graph,e,o) is None
    for left,right,test,a,b,_ in m.changes:
        assert a!=b and m.data[left+test]==a and m.data[right+test]==b
    for p,code in zip(m.prefix,m.codes):
        vm=Program.load(m.graph)
        state=vm.initial
        for a in p:state,_=vm.step(state,a)
        assert state==tuple(m.data[p+t] for t in m.axes)
    assert len(m.prefix)==len(set(m.codes))
    for i in range(len(m.axes)):
        cut=circuit(m.codes,m.edges,m.outputs,'cut',i)[0]
        sham=circuit(m.codes,m.edges,m.outputs,'sham',i)[0]
        assert compare(cut,e,o) is not None
        assert compare(sham,e,o) is None
        assert circuit(m.codes,m.edges,m.outputs)[0]==m.graph

def exhaust():
    tally=Counter()
    for machine in product(range(2),repeat=8):
        e=[machine[:2],machine[2:4]]
        o=[machine[4:6],machine[6:]]
        agent=Learner(2,8,author(e,o))
        agent.run(short_first())
        check(agent,e,o)
        assert len(agent.data)==8
        tally[len(agent.prefix)]+=1
    return dict(two_state=dict(tally))
if __name__=='__main__':print(json.dumps(exhaust()))
