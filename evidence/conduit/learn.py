"""One frozen release per arm. No world import, mask selection or goal access."""
import sys
from .editor import release
from .records import require,read,archive,measure,canonical,digest,total,FIRST
from .train import frozen,RELEASES

ARMS=('live','identity','restore','cut','sham','prior0','prior100','prior10000','shift',
      'repeat','random','empirical','ridge','pool','recent')
COLD=('live','pool','recent','empirical','ridge')


def priors(g):
    return {n:measure(frozen,g,n) for n in RELEASES}


def unit(t,params):
    arms={}
    require(t['sha']==digest(canonical([t['x'],t['y']])),'join')
    for arm in ARMS+tuple(m+'-cold' for m in COLD):
        m=arm.removesuffix('-cold')
        n=32 if arm!=m else 16
        key=int(m[5:]) if m.startswith('prior') else 1000
        d,fee=params[key]
        rule=m if m in ('pool','random','empirical','recent','ridge') else 'live'
        param=d[m if m in ['repeat','shift'] else 'true'] if m not in ('empirical','ridge') else None
        edit=m if m in ('cut','sham') else 'intact'
        trace=m in ('live','identity')
        z,c=measure(release,t['x'][:n],t['y'][:n],param,rule,edit,trace)
        if m in ('identity','restore'):
            original=arms['live']
            require(all(z[k]==original[k] for k in z if k!='events' or trace),'identity')
        arms[arm]=dict(z,cost=total(c,fee) if param is not None else c,build=c,
                       load=fee if param is not None else None)
    for m in ('cut','sham'):
        require(all(arms['live'][k]==arms[m][k] for k in ('cells','nodes','charge')),'matched cut')
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=arms)


def run(name):
    t=read('buy-'+name)
    params={g:priors(g) for g in range(FIRST,FIRST+8)}
    archive('learn-'+name,lambda g,k:unit(t[g,k],params[g]))


if __name__=='__main__':
    for schedule in sys.argv[1:]:
        run(schedule)
