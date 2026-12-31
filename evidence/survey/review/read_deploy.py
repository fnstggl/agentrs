"""Recover D01 program identities, empirical costs and survey grades."""
import argparse
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
if __package__:
    from . import survey_math as a
    from . import read_survey as u
else:
    import survey_math as a
    import read_survey as u

PLAIN=('library','random','nearest','linear','multiple','deep','known')


def digest(array):
    return a.sha(np.asarray(array,dtype=np.int8).tobytes())


def metric(train,z,y,target,ok):
    head,paid=a.fit(train,y)
    signed=z*head
    agree=(signed==target)
    a.check(agree.shape==(128,24) and np.all((z==1)|(z==2)),'prediction size')
    table=[[int(np.count_nonzero((z==i)&(np.abs(target)==j))) for j in (1,2)] for i in (1,2)]
    def hits(q):
        return int(np.count_nonzero(q)) if ok else 0
    return dict(ok=ok,head=head,paid_wrong=train.size-paid,confusion=table,
                head_floor=sum(min(row) for row in table),hits=hits(agree),q=hits(agree)/target.size,
                iid=hits(agree[:64]),persistence=hits(agree[64:]),whole=hits(agree.all(1)),
                inverse=hits(-signed==target),training=digest(train),raw=digest(z),prediction=digest(signed))


def verify_payload(arm,name):
    spec,info=a.parse(arm['raw'])
    a.check(spec==arm['spec'] and info['hash']==arm['sha'],'graph identity')
    a.check(all(arm[k]==info[k] for k in ('units','nodes','cells')),'graph charges')
    if name not in ('flat','oracle'):
        x,y=arm['fit'],arm['emission']
        u.cost(x)
        u.cost(y)
        added=dict(cpu=x['cpu']+y['cpu'],wall=x['wall']+y['wall'],kib=max(x['kib'],y['kib']))
        a.check(added==arm['cost'],'fit charges')
    return u.cost(arm['cost'],5)


def execution(arm,tape,goals):
    outputs=[]
    for x in (tape['x'],goals['x']):
        z=a.execute(arm['raw'],x)
        a.check(np.array_equal(z,a.predict(arm['spec'],x)),'graph meaning')
        outputs.append(z)
    return outputs


def fit_lock(tape,fits,stage,again):
    g,k=tape['g'],tape['k']
    x,y=tape['x'],tape['y']
    a.check(a.sha([x,y])==tape['sha']==fits['sha'],'paid tape')
    a.check(tape['prices']=={str(n):a.fees(n) for n in (16,32)},'action counts')
    models=PLAIN if stage=='plain' else ('rival',)
    names={j+s for j in models for s in ('','-cold')}
    if stage=='plain':
        names.update(['oracle','flat'])
        opt=fits['arms']
        a.check(opt['oracle']['spec']==a.source(g,k)[0] and opt['flat']['spec']=={'kind':'flat'},'baselines')
    a.check(names==set(fits['arms']) and set(fits['log'])=={'16','32'},'stage')
    for n in (16,32):
        log=fits['log'][str(n)]
        supported=u.laws(x[:n],np.abs(y[:n]))
        a.check(set(log)==set(models)|{'prefix','modes'} and a.sha([x[:n],y[:n]])==log['prefix'],'fit prefix')
        a.check({i:z[0] for i,z in supported.items()}==log['modes'],'observed law restrictions')
        if stage=='rival':
            diag=log['rival']
            modes,simple=u.rival_support(x[:n],y[:n],diag)
            m=fits['arms']['rival'+('-cold' if n==32 else '')]['spec']
            if simple:
                a.check(m==simple[0],'Rival control choice')
            else:
                best=max(modes,key=lambda name:diag[name+'_log_weight'])
                a.check(m['kind']==best,'Rival law choice')
            err=np.count_nonzero(a.predict(m,x[:n])!=np.abs(y[:n]))
            a.check(err==diag['paid_wrong'],'Rival fit quality')
    if again is not None:
        lock=dict(g=g,k=k,sha=tape['sha'],cost=again['cost'],steps=a.sha(fits['log']),actions=0,
                  released={m:v['sha'] for m,v in fits['arms'].items()})
        a.check(a.canonical(again)==a.canonical(lock),'fit playback')
        u.cost(again['cost'])


def record(tape,goals,fits,grade,stage,again,counts,scores):
    fit_lock(tape,fits,stage,again)
    k=tape['k']
    truth,sign=a.source(tape['g'],k)
    target=np.asarray(goals['y'])
    a.check(set(fits['arms'])==set(grade['arms']) and tape['sha']==grade['sha'],'grade membership')
    seen={}
    eligible=u.cost(tape['cost'],10)
    for name,arm in fits['arms'].items():
        spec=arm['spec']
        ok=verify_payload(arm,name) and eligible
        h=arm['sha']
        if h not in seen:
            seen[h]=execution(arm,tape,goals)
        tr,z=seen[h]
        wrong=None
        if 'field' in truth and 'field' in spec:
            e=sum(i!=j for i,j in zip(truth['field'],spec['field'],strict=True))
            wrong=min(e,576-e)
        law=spec['kind']==truth['kind']
        caps=(32,) if name.endswith('-cold') else (16,32)
        grades=grade['arms'][name]
        a.check(set(grades)==set(map(str,caps)),'freeze')
        for n in caps:
            row=grades[str(n)]
            u.cost(row['cost'])
            measured=metric(tr[:n],z,tape['y'][:n],target,ok)
            expected=dict(measured,artifact=h,law=law,wrong=wrong,cost=row['cost'])
            a.check(a.canonical(expected)==a.canonical(row),('grade',stage,name,tape['g'],k,n))
            a.check(measured['head']==sign and measured['inverse']==0,'display')
            if name=='oracle':
                a.check(np.array_equal(sign*z,target),'oracle quote')
            bucket=scores[k][f'{name}/{n}']
            for j in ('hits','iid','persistence','whole','paid_wrong'):
                bucket[j]+=measured[j]
            bucket['law']+=int(law)
            counts['metrics']+=1
        counts['artifacts']+=1
        counts['eligible']+=int(ok)
    a.check(set(seen)==set(grade['execution']),'graph invocations')
    for bill in grade['execution'].values():
        u.cost(bill)
    counts['unique_in_case']+=len(seen)


def stage_receipt(root,b,goals,stage,expect_replay):
    tapes=u.archive(root,'tapes-'+b)
    fits=u.archive(root,stage+'-'+b)
    grades=u.archive(root,'grade-'+stage+'-'+b)
    replay=u.archive(root,'again-'+stage+'-'+b) if expect_replay else [None]*len(tapes)
    counts=Counter()
    scores=defaultdict(lambda:defaultdict(Counter))
    for row in zip(tapes,goals,fits,grades,replay,strict=True):
        t,g,s,m,r=row
        record(t,g,s,m,stage,r,counts,scores)
    summary=dict(counts=counts,sha_fits=a.sha(fits),sha_scores=a.sha(grades),
                 sha_repeat=a.sha(replay) if expect_replay else None,sha_totals=a.sha(scores))
    summary['hit_totals']={k:{m:v['hits'] for m,v in scores[k].items()} for k in ('Lag','Run')}
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--buyers',choices=u.BUYERS,nargs='+',default=u.BUYERS)
    p.add_argument('--stages',choices=('plain','rival'),nargs='+',default=['plain','rival'])
    args=p.parse_args()
    goals=u.read_goals(args.root)
    print(a.canonical({s:{b:stage_receipt(args.root,b,goals,s,s=='plain' or b=='rival')
                          for b in args.buyers} for s in args.stages}).decode())
