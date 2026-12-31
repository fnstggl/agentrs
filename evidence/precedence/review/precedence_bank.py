"""Reconstruct the evaluator-only proposal coverage from archived programs."""
from pathlib import Path
import argparse
import numpy as np
if __package__:
    from . import precedence_math as m
else:
    import precedence_math as m

check=m.check
ARMS={'fit':('anneal','anneal-cold'),
      'learn':('live','disabled','shift','live-cold','live-long-cold')}


def score(t,n,candidates,goal,gold):
    mode,p=zip(*candidates)
    mode=np.asarray(mode)
    p=np.asarray(p)
    check(set(mode)=={2,3} and np.all(np.sort(p)==np.arange(30)),'legal proposals')
    def run(words):
        v=np.empty((len(mode),*words.shape),dtype='u1')
        for law in (2,3):
            v[mode==law]=m.orders(law,p[mode==law],words)
        return v
    paid=run(np.array(t['x'][:n]))
    bad=(paid!=t['y'][:n]).sum((1,2))
    flip=bad>12*n
    loss=np.minimum(bad,n*24-bad)
    success=((run(goal)^flip[:,None,None])==gold).sum((1,2))
    return dict(paid=loss.tolist(),hits=success.tolist(),best=int(success.max()),
                chosen=int(success[loss.argmin()]),met=int((success*20>=19*gold.size).sum()))


def run(root):
    totals={}
    for stage,arms in ARMS.items():
        for buyer in ('plain','active'):
            by=totals[stage+'-'+buyer]={}
            inputs=[m.read(root,k+'-'+buyer) for k in ('buy',stage,'grade-'+stage,'bank-'+stage)]
            for t,a,g,z in zip(*inputs,strict=True):
                check(t['sha']==a['sha']==g['sha']==z['sha'] and set(z['arms'])==set(arms),'link')
                m.eligible(z['cost'])
                spec,h=m.draw(t['g'],t['k'])
                x=m.future(t['g'])
                gold=m.simulate(spec,x)^h
                for name in arms:
                    w=a['arms'][name]['work']
                    record=z['arms'][name]
                    if 'terminal' not in w:
                        check(record==dict(search=False),'shortcut')
                        continue
                    n=32 if name.endswith('-cold') else 16
                    terminal=[[r[0],r[1:31]] for r in w['terminal']]
                    end=score(t,n,terminal,x,gold)
                    check(end['chosen']==g['arms'][name][str(n)]['hits'] and
                          end['paid']==[r[31] for r in w['terminal']],'reported selection')
                    first=None
                    if 'initial' in w:
                        start=[[j,p] for j,sub in enumerate(w['initial'],2) for p in sub]
                        first=score(t,n,start,x,gold)
                    check(record==dict(search=True,final=end,initial=first),'program bank')
                    out=by.setdefault(t['k'],{}).setdefault(name,{})
                    for step,values in (('initial',first),('terminal',end)):
                        if values:
                            counts=out.setdefault(step,dict(cases=0,candidates=0,met=0,
                                                            solved=0,best=0,chosen=0))
                            counts['cases']+=1
                            counts['candidates']+=len(values['hits'])
                            counts['met']+=values['met']
                            counts['solved']+=int(values['met']>0)
                            counts['best']+=values['best']
                            counts['chosen']+=values['chosen']
    return totals


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    print(m.canonical(run(parser.parse_args().root)).decode())
