"""Check the contract between learned generation, belief packing and VM."""
from screen import reconstruct,h
from fit import task
from grammar import apply,words,export,head,compile_graph
from induction import Search
from packing import plan,execute,fit,reply
import numpy as np
import json

def demo(seed,x,ask,rank,motifs):
    # No use of evaluation features. Use four teacher-generated
    # alternatives to a 16th reading, with a simulated later pool.
    s=Search(x,seed,rank,motifs=motifs)
    seen=[]
    for n in [8,10,12,14,15]:
        seen.extend(ask(i) for i in range(len(seen),n))
        a=np.arange(n)
        s.advance(a,np.array(seen))
    xs=words(x)
    bank=[]
    for c in s.live:
        g=export(c,s.memory[c],a,np.array(seen),s.d)
        p=compile_graph(g,head(apply(g,x),a,np.array(seen)))
        bank.append(p)
    paid=list(zip(xs[:15],seen))
    info=dict(seed=seed,cost=s.cost,bank=[h(p.dump()) for p in bank])
    # Explicitly count model miss. No relaxing the consistency filter.
    eligible=[p for p in bank if all(reply(p,w)==v for w,v in paid)]
    info['supported']=len(eligible)
    if not eligible:return dict(**info,reason='empty support')
    try:p=plan(bank,paid,xs[35:51],xs[19:35],xs[15:19],.001)
    except ValueError as exc:
        if str(exc) not in ('support bound','all alternatives exceed D01 cap'):raise
        return dict(**info,reason=str(exc))
    commits=[]
    def get(w):
        assert len(commits)==1
        return ask(15+xs[15:19].index(w))
    branch,tape,vm=execute(p,paid,commits.append,get)
    info.update(choice=p['choice'],digest=h(commits[0]),bill=p['bill'],scores=[z.get('score') for z in p['options']])
    if branch is None:return dict(**info,reason='missed reply')
    info.update(states=branch['states'],subgraphs=len(branch['fields']),paid=len(tape),
                lock=h(branch['lock']),first=h(vm.dump()))
    if len(tape)==16:
        data=tape+[(xs[i],ask(i)) for i in range(19,35)]
        info['second']=h(fit(branch['lock'],data).dump())
    return info

if __name__=='__main__':
    rank,motifs,_,_=reconstruct()
    for seed in range(12):
        x,y=task(seed) # existing procedural practice, no target data
        calls=[]
        def ask(i):
            assert i not in calls and i<35
            calls.append(i)
            return int(y[i])
        r=demo(seed,x[:72],ask,rank,motifs)
        print(json.dumps(dict(**r,calls=calls),separators=(',',':')),flush=True)
