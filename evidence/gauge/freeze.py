"""Grade only delivered programs. Compute a separate unattainable receiver-choice diagnostic."""
import sys
import numpy as np
from lab.terms import build
from .release import expand
from .grade import grade
from .records import archive,read,measure,require,digest,canonical
from .edits import variants,forecast,fit,predict


def rebuild(v):
    raw=expand(v['raw'])
    require(raw==build(v['weights'],v['output']).dump() and digest(raw.encode())==v['sha'],'identity')
    require((v['nodes'],v['cells'],v['units'])==(14,1,14652),'matching')
    return dict(v,raw=raw)


def score_bank(t,goal,old,d,scores):
    x=np.array(t['x'],dtype=np.int16)[None]
    y=np.array(t['y'])[None]
    prob=(32*goal['a']+goal['b']*np.array(goal['z']))/3200
    records={}
    for key,tag in (('16',''),('32','-cold')):
        row=old['arms']['live'+tag]
        log=d['logs'][key]
        grid,mask=variants([row['weights']])
        ids=np.flatnonzero(mask[0])
        require(ids.tolist()==log['allowed'] and digest(grid[0].tobytes())==log['projections'],'bank')
        future=forecast(grid,np.array([goal['x']],dtype=np.int16))
        measured=forecast(grid,x)
        for n in ((16,32) if key=='16' else (32,)):
            head,ll=fit(measured[:,:,:n],y[:,:n])
            p=predict(head,future)
            q=1-np.abs(p-prob).mean((2,3))[0]
            for m,j in log['chosen'].items():
                entry=scores[m+tag][str(n)]
                require(j in ids and (not entry['ok'] or abs(q[j]-entry['q'])<1e-12),'selected')
            best=int(ids[q[ids].argmax()])
            records[key+'/'+str(n)]=dict(peak=float(q[best]),best=best,q=q.tolist(),
                    raw=digest(future.tobytes()),regret=float(q[best]-q[log['chosen']['both']]))
    return records


def unit(t,f,goal,source):
    arms={m:rebuild(z) for m,z in f['arms'].items()}
    r=grade(t,dict(f,arms=arms),goal)
    for suffix in ('','-cold'):
        for n,q in r['arms']['both'+suffix].items():
            a=r['arms']['restore'+suffix][n]
            b=r['arms']['sham'+suffix][n]
            require(q['artifact']==a['artifact'] and q['prediction']==a['prediction']==b['prediction'],
                    'sham and restoration')
    values,fee=measure(score_bank,t,goal,source,f,r['arms'])
    return dict(r,bank=values,diagnostic=fee)


if __name__=='__main__':
    goals=read('goals')
    for b in sys.argv[1:]:
        a=[read('tapes-'+b),read('preserve-'+b),goals,read('learn-'+b)]
        archive('grade-preserve-'+b,lambda g,k:unit(*[q[g,k] for q in a]))
