"""Visible-tape acquisition, refitting and search. No held goal access."""
from collections import Counter
from time import process_time
import numpy as np
from lab.graph import check
from work.route import canonical,digest
from .forward import Trial,forward
from .invert import enumerate_programs

BUYERS=('fixed','passive','active')


def sha(x):
    return digest(canonical(x))


def subsample(bank):
    return [bank[i] for i in np.linspace(0,len(bank)-1,512,dtype=int)] if len(bank)>512 else bank


def output(bank,tapes):
    trial=Trial(tapes)
    data=np.vstack([trial.predict(bank[j:j+512]) for j in range(0,len(bank),512)])
    return data.reshape(len(bank),len(tapes),len(tapes[0])),trial.meter


def consistent(rows):
    bank,stats=enumerate_programs(rows)
    if bank:
        pred,meter=output(bank,[x for x,v in rows])
        y=np.asarray([v for x,v in rows])
        check(np.all(pred==y[:,1:]-y[:,:1]))
        stats['check']=meter
    stats['signature']=sha(bank)
    return bank,stats


def buy(start,fixed,menu,buyer,ask):
    t=process_time()
    rows=[[w,ask(w)] for w in start]
    bank,initial=consistent(rows)
    commits=[]
    cost=Counter()
    for i,words in enumerate(menu):
        if buyer!='active':
            words=[fixed[i] if buyer=='fixed' else words[0]]
        if bank:
            focus=subsample(bank)
        else:
            alternative,pool,bill=forward(rows)
            cost['fallback_steps']+=bill['work']['steps']
            focus=[alternative['local']]
        pred,m=output(focus,words)
        cost.update(m)
        scores=[len(focus)**2-sum(p*p for p in Counter(map(bytes,z)).values())
                for z in pred.swapaxes(0,1)]
        j=scores.index(max(scores))
        log=dict(prefix=sha(rows),bank=sha(bank),sample=sha(focus),n=len(bank),menu=sha(words),
                 scores=scores,j=j,tape=words[j],forecasts=digest(pred.astype('i1').tobytes()))
        commits.append(dict(log,seal=sha(log)))
        answer=ask(words[j])
        rows.append([words[j],answer])
        if bank:
            if len(bank)==len(focus):
                y=pred[:,j]
            else:
                out,m=output(bank,[words[j]])
                cost.update(m)
                y=out[:,0]
            ok=np.all(y==np.asarray(answer[1:])-answer[0],axis=1)
            bank=[g for g,x in zip(bank,ok) if x]
    return rows,dict(prefix=initial,commits=commits,bank=sha(bank),count=len(bank),
                     work=dict(cost),cpu=process_time()-t)


def solve(rows,design):
    graphs,b,cost=forward(rows)
    t=process_time()
    bank,stats=consistent(rows)
    focus=subsample(bank) or [graphs['local']]
    graphs['inverse']=focus[0]
    if len(focus)>1:
        values,m=output(focus,design)
        scores=[0]*len(focus)
        for col in values[:,:,-1].T:
            counts=np.bincount(col+12,minlength=25)
            scores=[a+int(n) for a,n in zip(scores,counts[col+12])]
        stats.update(design=m,votes=scores)
        i=scores.index(max(scores))
    else:
        i=0
    graphs['vote']=focus[i]
    stats.update(sample=sha(focus),choice=i,cpu=process_time()-t)
    return graphs,dict(inverse=stats,forward=cost)
