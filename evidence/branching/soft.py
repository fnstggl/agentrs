import json
import numpy as np
from fit import task
from screen import reconstruct,h
from induction import Search
from grammar import apply,export,compile_graph,words,head
from packing import execute,fit
from channel import plan

def trial(seed,model,motifs,ref):
    x,y=task(seed)
    x=x[:72]
    s=Search(x,seed,model,motifs=motifs)
    for n in (8,10,12,14,15):
        idx=np.arange(n)
        s.advance(idx,y[:n])
    bank=[]
    for c in s.live:
        g=export(c,s.memory[c],idx,y[:n],s.d)
        bank.append(compile_graph(g,head(apply(g,x),idx,y[:n])))
    assert [h(p.dump()) for p in bank]==ref['bank']
    xs=words(x)
    paid=list(zip(xs[:15],y[:15].tolist()))
    design=plan(bank,paid,xs[35:51],xs[19:35],xs[15:19],.001)
    committed=[]
    calls=[]
    def ask(w):
        assert len(committed)==1 and not calls
        calls.append(15+xs[15:19].index(w))
        return int(y[calls[0]])
    b,tape,p=execute(design,paid,committed.append,ask)
    z=dict(seed=seed,choice=design['choice'],billed=design['bill'],prior=design['prior'],
           values=[row['score'] for row in design['options']],paid=len(tape),event=h(committed[0]),
           fields=b['fields'],reply=b['y'],posterior=b['posterior'],lock=h(b['lock']),first=h(p.dump()))
    if len(tape)==16:
        late=tape+list(zip(xs[19:35],y[19:35].tolist()))
        z.update(second=h(fit(b['lock'],late).dump()))
    return z

if __name__=='__main__':
    model,motifs,_,_=reconstruct()
    for z in map(json.loads,open('bridge.jsonl')):
        print(json.dumps(trial(z['seed'],model,motifs,z),separators=(',',':')),flush=True)
