"""Buyer sees schedules and paid binary outcomes. No hidden scores or structure."""
from time import process_time
import numpy as np
from lab.graph import check
from work.route import digest,canonical
from . import duo_inverse as inv
from .features import matrix,signals,LINKS,isolate,predict
from .search import controls

BUYERS=('passive','fixed','design','active')
LATE_COUNT=3857817600


def sha(x):
    return digest(canonical(x))


def core_menu(offer):
    return offer+[q for link in LINKS for q in (isolate(*link),isolate(*link)[::-1])]


def public_plan(initial,offers):
    invcov=np.eye(84)
    out=[]
    for i,choices in enumerate([[x] for x in initial]+offers):
        bias,x=matrix(choices)
        x=x.astype(float)/np.sqrt(1+(bias+.5)**2)[:,None]
        residual=x@invcov
        gain=np.sum(residual*x,1)
        j=int(np.argmax(gain))
        invcov-=np.outer(residual[j],residual[j])/(1+gain[j])
        if i>=len(initial):
            out.append((j,gain.tolist()))
    return out


def utility(rows,choices,design,step):
    # Conditional changed hypotheses, plus an explicit protected old atom when feasible.
    bank,info=inv.draw(rows,size=1024,seed=761124+step,shortcut=False)
    p=1. if info['flip'] else 0.
    if not p and info['old']:
        p=LATE_COUNT/(LATE_COUNT+160*info['direct']+info['delayed'])
    check(len(bank)>0 or p==1.)
    if info['flip']:
        bank=[]
    predictions=np.hstack([predict([[]]+bank,pairs) for pairs in (choices,design)])^info['flip']
    w=np.array([p]+[(1-p)/max(1,len(bank))]*len(bank))
    y=predictions.astype(float)
    x=y[:,:len(choices)]
    goal=y[:,len(choices):]
    response=w@x
    base=w@goal
    yeswin=(x.T*w)@goal
    nowin=base-yeswin
    yes=np.maximum(yeswin,response[:,None]-yeswin)
    no=np.maximum(nowin,1-response[:,None]-nowin)
    utility=(yes+no).mean(1)+.001*response*(1-response)
    j=int(np.argmax(utility))
    return j,dict(inverse=info,old=p,programs=len(w),forecast=digest(predictions.tobytes()),
          response=response.tolist(),value=utility.tolist(),bills=predictions.size)


def buy(opening,fixed,options,design,buyer,ask):
    tick=process_time()
    menu=list(map(core_menu,options))
    schedule=public_plan(opening,menu) if buyer=='design' else None
    rows=[[a,b,ask(a,b)] for a,b in opening]
    log=[]
    for i,choices in enumerate(menu):
        if buyer=='active':
            j,stats=utility(rows,choices,design,i)
        else:
            if buyer=='fixed':
                choices=[fixed[i]]
            elif buyer=='passive':
                choices=options[i][:1]
            j,reason=schedule[i] if schedule else (0,None)
            flip,_=signals(rows)
            stats=dict(response=(predict([[]],choices)[0]^flip).tolist(),value=reason,bills=len(choices))
        a,b=choices[j]
        raw=dict(prefix=sha(rows),choices=sha(choices),pick=j,forecast=stats,question=[a,b])
        log.append(dict(raw,seal=sha(raw)))
        rows.append([a,b,ask(a,b)])
    return rows,dict(log=log,cpu=process_time()-tick)


def solve(rows):
    tick=process_time()
    graphs,info=controls(rows)
    spent=process_time()-tick
    tick=process_time()
    proposal,stats=inv.solve(rows,shortcut=False)
    graphs['inverse']=[] if stats['old'] else proposal
    graphs['changed']=proposal
    proposals=rows if not stats['flip'] else []
    if proposals and stats['count']:
        f,_=signals(rows)
        check(np.array_equal(predict([proposal],[u[:2] for u in rows])[0]^f,[r[-1] for r in rows]))
    return graphs,dict(controls=info,cpu=spent,inverse=stats,solve_cpu=process_time()-tick)
