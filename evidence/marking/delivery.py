"""Grade exactly what was served and check repeated execution against the original commits."""
import sys
from lab.integer_batch import run
from .records import read,archive,measure,total,require,canonical,digest,eligible
from .logic import restore,fit
from .grade import quality
from .service import METHODS,DEADLINES


def validate(t,f,ref,goal):
    x,y=t['x'],t['y']
    require(t['sha']==f['sha']==ref['sha']==digest(canonical([x,y])),'purchase')
    baseline=f['runs']['many']['streams']['cold']
    scores={}
    all_marks={}
    for name,ns in DEADLINES.items():
        u=f['runs'][name]
        require(set(u['order'])==set(METHODS)==set(u['streams']),'methods')
        scores[name]={}
        for m,a in u['streams'].items():
            bill=a['load']
            ok=eligible(bill) and eligible(t['cost'],10)
            require(set(a['rows'])==set(map(str,ns)) and a['prior']==baseline['prior'],'stream')
            out={}
            for n in ns:
                p=str(n)
                z=a['rows'][p]
                bill=total(bill,z['request'])
                ok=ok and eligible(bill) and z['stored']<=2**20
                require(z['bill']==bill and z['ok']==ok,'price')
                require(z['prefix']==digest(canonical([x[:n],y[:n]])),'future')
                r=baseline['rows'][p]
                require(all(z[k]==r[k] for k in ('code','loss','offers','seals','rank','delivery')),'service')
                q=z['program']
                vm=restore(q)
                if n in (16,32):
                    require(q['sha']==ref['arms']['live' if n==16 else 'live-cold']['sha'],'original')
                    log=ref['logs'][p]['notes']['live']
                    require(z['seals']==[o['future'] for o in log['offers']],'original fragment error')
                if p not in all_marks:
                    w=fit(q,x[:n],y[:n])
                    test=quality(run(vm,goal['x'])^w['flip'],goal['y'])
                    all_marks[p]=(w,test)
                w,marked=all_marks[p]
                wire=canonical([vm.dump(),w['flip']])
                require(q['head']==w and z['wire']==len(wire) and z['delivery']==digest(wire),'bytes')
                out[p]=dict(marked,q=marked['equal']/3072 if ok else 0,ok=ok,delivery=z['delivery'])
            scores[name][m]=out
    return scores


def unit(t,*args):
    q,c=measure(validate,t,*args)
    return dict(g=t['g'],k=t['k'],sha=t['sha'],records=q,cost=c)


if __name__=='__main__':
    for b in sys.argv[1:]:
        stages=[read(stage+b) for stage in ('tapes-','service-','search-')]+[read('goals')]
        archive('service-grade-'+b,lambda g,k:unit(*[z[g,k] for z in stages]))
