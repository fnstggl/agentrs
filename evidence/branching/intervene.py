"""On the same practice transactions, vary only what reply the writer believes."""
from soft import *
from packing import Program,reply
from lab.integer_batch import run

def audit(seed,model,motifs,ref):
    x,y=task(seed)
    s=Search(x[:72],seed,model,motifs=motifs)
    for n in (8,10,12,14,15):
        idx=np.arange(n)
        s.advance(idx,y[:n])
    bank=[]
    for c in s.live:
        g=export(c,s.memory[c],idx,y[:n],s.d)
        bank.append(compile_graph(g,head(apply(g,x[:72]),idx,y[:n])))
    px=words(x)
    paid=list(zip(px[:15],y[:15].tolist()))
    design=plan(bank,paid,px[35:51],px[19:35],px[15:19],.001)
    assert ref['event']==h(json.dumps(design,sort_keys=True))
    j=design['choice']
    act=design['options'][j]
    if not j:return dict(seed=seed,stop=True)
    assert 14+j==px.index(act['w'],15)
    real=int(y[14+j])
    assert real==ref['reply']
    tape=paid+[(act['w'],real)]
    later=tape+list(zip(px[19:35],y[19:35].tolist()))
    # Words 72+ were used to train the procedure. Diagnostic behavior only.
    def replay(branch):
        lock=branch['lock']
        a,b=[fit(lock,t) for t in [tape,later]]
        before,after=[run(vm,px[72:])[:,-1] for vm in [a,b]]
        return dict(lock=h(lock),early=h(a.dump()),late=h(b.dump()),
            scores=[int((v==y[72:]).sum()) for v in [before,after]],changes=int((before!=after).sum()),
            out=h(after.tolist()))
    results=[replay(branch) for branch in act['branches']]
    selected=results[real]
    assert selected['early']==ref['first'] and selected['late']==ref['second']
    assert selected==replay(act['branches'][real])
    return dict(seed=seed,true=real,branches=results,stop_lock=replay(design['options'][0]['branches'][0]))
if __name__=='__main__':
    model,motifs,_,_=reconstruct()
    for row in map(json.loads,open('soft.jsonl')):
        print(json.dumps(audit(row['seed'],model,motifs,row),separators=(',',':')),flush=True)
