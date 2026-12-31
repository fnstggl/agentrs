"""Coverage of retained programs and orientation-aware evaluation of every subset."""
from collections import Counter
from pathlib import Path
import argparse
import numpy as np
if __package__:
    from . import gate_math as g, precedence_bank as b
else:
    import gate_math as g, precedence_bank as b
m=g.m
check=m.check


def preserved(t,record,issue,grade,stats):
    check(t['sha']==record['sha']==issue['sha']==grade['sha'],'retained tape')
    check(set(record['arms'])=={'anchor','paid','no-info','anchor-cold'},'coverage roster')
    x=m.future(t['g'])
    spec,h=m.draw(t['g'],t['k'])
    gold=m.simulate(spec,x)^h
    for key,raw in record['arms'].items():
        log=issue['arms'][key]['work']
        n=32 if key.endswith('-cold') else 16
        if 'terminal' not in log:
            check(raw==dict(search=False),'lag')
            continue
        first=[[i,layout] for i,layouts in enumerate(log['initial'],2) for layout in layouts]
        final=[[v[0],v[1:31]] for v in log['terminal']]
        initial=b.score(t,n,first,x,gold)
        terminal=b.score(t,n,final,x,gold)
        terminal['chosen']=terminal['hits'][log['rank']]
        check(terminal['paid']==[v[31] for v in log['terminal']] and
              initial['paid']==[v[0] for v in log['scores2']] and
              terminal['chosen']==grade['arms'][key][str(n)]['hits'],'choice')
        check(raw==dict(search=True,initial=initial,final=terminal),'program coverage')
        stats.update(preserved_candidates=len(first)+len(final))
        stats.update({f'initial_met_{n}':initial['met'],f'terminal_met_{n}':terminal['met']})


def forecasts(t,spec):
    check(spec[0] in (2,3),'structural bank')
    x=np.asarray(t['x'])
    held=m.future(t['g'])
    full=g.sweep(spec,np.concatenate([np.pad(x,((0,0),(0,12))),held]))
    for mode,output in ((spec[0],full[-1]),(spec[0]+2,full[0])):
        check(np.array_equal(output[:len(x),:24],m.simulate([mode,spec[1]],x)) and
              np.array_equal(output[len(x):],m.simulate([mode,spec[1]],held)),'mask endpoints')
    return full[:,:len(x),:24],full[:,len(x):]


def outcomes(t,spec,paid,pred,gold,n):
    replies=np.asarray(t['y'][:n])
    raw=paid[:,:n]
    errors=(raw!=replies).sum((1,2))
    h=errors>12*n
    cost=np.minimum(errors,24*n-errors)
    correct=((pred^h[:,None,None])==gold).sum((1,2))
    return cost,h,correct


def coverage(t,spec,cap,s,actual_bank,issued):
    if spec[0]<2:
        check(actual_bank is None and issued==spec,'control')
        return {}
    check(set(actual_bank)==({str(cap),'32'}) and issued[:2]==[spec[0]+4,spec[1]],'bank index')
    fresh=m.future(t['g'])
    actual,h=m.draw(t['g'],t['k'])
    gold=m.simulate(actual,fresh)^h
    paid,pred=forecasts(t,spec)
    s.update(subsets=64,bank_scripts=64*(32+256))
    result={}
    for n in sorted({cap,32}):
        errors,heads,hits=outcomes(t,spec,paid,pred,gold,n)
        best=int(hits.argmax())
        observed=dict(best=best,inv=heads.astype(int).tolist(),hits=hits.tolist(),
                      choice=issued[2],met=int(hits[best]*20>=19*fresh.size))
        check(observed==actual_bank[str(n)],'oracle bound')
        s.update(calibrated_hypotheses=64)
        raw=(paid[:,:n]!=(np.asarray(t['y'][:n])^int(np.count_nonzero(t['y'][:2])>24))).sum((1,2))
        result[str(n)]=dict(best=int(hits[best]),mask=best,maxima=int((hits==hits[best]).sum()),
                            met=int((hits*20>=19*fresh.size).sum()),full=int(hits[-1]),none=int(hits[0]),
                            paid=int(hits[errors.argmin()]),opening=int(hits[raw.argmin()]),
                            flips=int((heads!=h).sum()),errors=int(errors.min()),
                            score_digest=m.sha([errors.tolist(),heads.tolist(),hits.tolist()]))
    return result


def run(root):
    result={}
    for buyer in ('plain','active'):
        stats=Counter()
        panels={}
        files=[m.read(root,k+'-'+buyer) for k in
               ('buy','bank-preserve','preserve','grade-preserve','rivals','gate-bank','gates')]
        for t,record,anchor,score,rival,bank,deploy in zip(*files,strict=True):
            preserved(t,record,anchor,score,stats)
            check(rival['sha']==t['sha']==bank['sha']==deploy['sha'],'rival tape')
            check(set(bank['arms'])=={'gate','own','gate-cold','own-cold'},'bank roster')
            m.eligible(bank['cost'])
            row={}
            for choice,archive in [('anchor',anchor),('rival',rival)]:
                for cap in (16,32):
                    key=choice+('-cold' if cap==32 else '')
                    issued=archive['arms'][key]
                    check(issued['prefix']==m.sha([t['x'][:cap],t['y'][:cap]]),'bank deadline')
                    tag=('own' if choice=='anchor' else 'gate')+('-cold' if cap==32 else '')
                    window=coverage(t,issued['spec'],cap,stats,bank['arms'][tag],
                                    deploy['arms'][tag]['spec'])
                    if window:
                        row[key]=window
            if row:
                panels[f"{t['g']}/{t['k']}"]=row
        result[buyer]=dict(stats=stats,panel=panels)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    print(m.canonical(run(p.parse_args().root)).decode())
