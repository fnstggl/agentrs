"""Independent head and frozen execution on all observed and held traces."""
from collections import Counter
from pathlib import Path
import sys
if __package__:
    from . import setting as s,integer_read as vm,joint_history as h,setting_proof as proof
else:
    import setting as s,integer_read as vm,joint_history as h,setting_proof as proof
require=s.require
STAGES=('16','frozen','32')


def graph(model,words):
    require(type(model['shift']) is bool,'shift')
    raw=model['raw']
    proof.prove(raw,model['shift'],tuple(model['masks']))
    z,c=vm.evaluate(raw,tuple(map(tuple,words)))
    require(s.feasible(words,model['shift'],model['masks'])==z,'VM feasibility')
    return z,c


def score(rec,z,y,truth,digest,usable=True):
    n=len(y)
    require(rec['hash']==digest and rec['z']==z[32:] and rec['fit_z']==z[:n],'outputs')
    coeff=s.head(z[:n],y)
    error=max(abs(actual-float(pred)) for actual,pred in zip(rec['head'],coeff,strict=True))
    all_,long,short=s.quality(coeff,z[32:],truth)
    if not usable:
        all_=long=short=0
    delta=max(abs(rec['q']-float(all_)),abs(rec['long']-float(long)))
    require(error<1e-12 and delta<1e-12,'calibration')
    return error,delta,float(all_),float(long),float(short)


def decisions(tape,fit,grade,goal):
    x,y=h.check_tape(tape)
    w=goal['x']
    truth=s.site(tape['g'],tape['k']).prices(w)
    require(goal['truth']==truth and grade['goals']==goal['digest']==s.sha(w),'grade price')
    require(abs(grade['sentinel']-(1-sum((20-2*i)**2 for i in truth)/102400))<1e-12,'sentinel')
    require(fit['sha']==grade['sha']==tape['sha'],'evidence')
    require(set(fit['arms'])==set(grade['arms']),'solver set')
    ok=h.eligible(tape['cost'])
    out={}
    largest=Counter()
    for method,locks in fit['arms'].items():
        records=grade['arms'][method]
        require(set(locks)=={'16','32'} and set(records)==set(STAGES),'coverage')
        vals=[]
        for n in (16,32):
            model=locks[str(n)]
            digest=s.sha(model['raw'].encode())
            z,c=graph(model,x+w)
            largest|=Counter(c)
            require(digest==model['hash'] and all(c[k]==model[k] for k in ('nodes','cells','bytes'))
                   and model['within'] is h.eligible(model['cost'])
                   and model['prefix']==s.sha([x[:n],y[:n]]),'fit commitment')
            valid=ok and h.eligible(model['cost'])
            for name,m in ([('16',16),('frozen',32)] if n==16 else [('32',32)]):
                rec=records[name]
                usable=valid and h.eligible(rec['cost'])
                require(rec['within'] is usable and rec['prefix']==s.sha([x[:m],y[:m]]),'head commitment')
                error,delta,q,long,short=score(rec,z,y[:m],truth,digest,usable)
                vals.append(dict(q=q,long=long,short=short,error=error,delta=delta,eligible=usable,
                           raw=digest,coeff=rec['head'],structure=int(z[32:]==s.site(tape['g'],tape['k']).clean(w))))
        require(vals[0]['raw']==vals[1]['raw'],'freeze')
        out[method]=vals
    return out,largest


def summary(rows):
    require(len(rows)==8,'paired count')
    def quality(key,i):
        return [z[i][key] if z[i]['eligible'] else 0. for z in rows]
    q=[quality('q',i) for i in range(3)]
    d=[quality('long',i) for i in range(3)]
    return dict(q=[sum(x)/8 for x in q],long=[sum(x)/8 for x in d],
             goals=[sum(v>=.97 for v in x) for x in q],
             failures=[sum(not r[i]['eligible'] for r in rows) for i in range(3)],
             structure=[sum(r[i]['structure'] for r in rows) for i in range(3)],
             frozen_changes=sum(r[0]['coeff']!=r[1]['coeff'] for r in rows),
             frozen_gains=sum(a<b for a,b in zip(q[0],q[1])),
             groups=s.sha([q,d]))


def audit(folder,buyer):
    tape,fit,grade=[h.read(folder,q,buyer) for q in ('tapes','fit','grade')]
    goal=h.read(folder,'goals')
    methods=list(next(iter(fit.values()))['arms'])
    pools={key:{k:[] for k in s.LAWS} for key in methods}
    peak=Counter()
    drift=[]
    for index in h.KEYS:
        row,c=decisions(tape[index],fit[index],grade[index],goal[index])
        require(set(row)==set(methods),'method')
        peak |= c
        for key,measurements in row.items():
            pools[key][index[1]].append(measurements)
            drift.extend(measurements)
    return dict(archives=[s.sha(list(x.values())) for x in (tape,fit,grade,goal)],
          methods=len(pools),exports=80*len(pools),fits=len(drift),forecasts=256*len(drift),peak=peak,
          max_head=max(t['error'] for t in drift),max_grade=max(t['delta'] for t in drift),
          table={key:{k:summary(vals) for k,vals in q.items()} for key,q in pools.items()},
          application=h.timing(rec['cost'] for r in grade.values()
                               for d in r['arms'].values() for rec in d.values()),
          costs={name:h.timing(arm['cost'] for f in fit.values() for arm in f['arms'][name].values())
                 for name in methods})


if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path('joints')
    print(s.canonical({b:audit(folder,b) for b in sys.argv[2:] or s.BUYERS}).decode())
