"""Mechanism tests. Four supplied rival programs and a finite proof, not a panel."""
from packing import *
from grammar import compile_graph
import itertools

def test():
    # One analytic binary boundary, four possible locations under the
    # existing D01 nearest-center grammar. Full input range is 0..30.
    # Observed extremes have the same labels for all four hypotheses.
    centers=[(1,7),(4,14),(12,22),(20,28)]
    bank=[compile_graph(dict(d=1,code=[[],[0]],centers=[[a],[b],[b]]),[0,1,1]) for a,b in centers]
    questions=[[i] for i in range(31)]
    past=[([0],0),([30],1)]*7+[([1],0)]
    later=[[i] for i in (0,2,6,8,12,14,16,19,20,23,24,25,26,27,28,29)]
    probes=[[3],[7],[14],[21],[28]]
    p=plan(bank,past,questions,later,probes,.001)
    assert p['choice']!=0
    stop=plan(bank,past,questions,later,probes,1.)
    assert stop['choice']==0
    duplicate=plan(bank+[bank[0]]*96,past,questions,later,probes,.001)
    assert duplicate['options']==p['options']
    small=plan(bank,past,questions,later,probes,.001,2)
    assert small['options'][small['choice']]['score']<p['options'][p['choice']]['score']
    # Independent count of required states across the 31 possible words.
    checks=[]
    for size in [2,3]:
        for n in range(1,8):
            assert len(list(partitions(n,size)))==len({tuple(sorted(tuple(k for k,v in enumerate(z) if v==i)
              for i in set(z))) for z in itertools.product(range(size),repeat=n)})
    for model in bank:
        events=[]
        def buy(w):
            assert len(events)==1 and w==p['options'][p['choice']]['w']
            return reply(model,w)
        b,tape,early=execute(p,past,events.append,buy)
        assert b and len(tape)==16
        data=tape+[(w,reply(model,w)) for w in later]
        assert len(data)==32
        late=fit(b['lock'],data)
        def score(vm):
            return sum(reply(vm,w)==reply(model,w) for w in questions)
        group=[bank[i] for i in b['indices']]
        sub=[group[i] for i in b['fields']]
        m={tuple(k):v for k,v in b['mapping']}
        assert join(sub,m)==b['lock']
        damaged=[score(fit(join(sub,m,i),data)) for i in range(len(sub))]
        values=[score(early),score(late),*damaged]
        assert score(fit(join(sub,m),data))==score(late)
        checks.append(values)
    rejected=execute(p,past,lambda s:None,lambda w:2)
    assert rejected[0] is None and len(rejected[1])==16
    # Different timesteps in a recurrent program must still read disjoint cells.
    a=Program(dict(initial=[0],nodes=[['input'],['read',0],['write',0,0]],out=1))
    b=Program(dict(initial=[1],nodes=[['input'],['read',0],['write',0,0]],out=1))
    graph=Program.load(join([a,b],{(0,1):2,(0,0):1,(1,1):0}))
    assert graph.run([1,0,0])==[2,0,1]
    return dict(outcomes=checks,bill=p['bill'],choice=p['choice'],options=[
        [t['w'],t['score'],[[b['necessary'],b['states'],b['hits']] for b in t['branches']]]
        for t in p['options']],small=small['options'][small['choice']]['score'])
if __name__=='__main__':print(json.dumps(test()))
