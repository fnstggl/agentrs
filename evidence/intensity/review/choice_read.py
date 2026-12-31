"""Replay two-offer deployment decisions, paths, readouts and finite panel bounds."""
from itertools import combinations_with_replacement
from pathlib import Path
from collections import Counter
import numpy as np
from intensity.review import (intensity_math as m, intensity_grade_read as grade,
    intensity_buy_read as buy, secondary_editor_read as editor)
if __package__:
    from . import veto_learning as l
else:
    import veto_learning as l

check=m.check
NAMES=('true','shift','sse')
ROOT=Path('intensity')
PHASES=('initial','frozen','fresh')


def seed(x,y,log,stats):
    # Extend the independent feedback reader's regression to all 91 pairs.
    family=[tuple(map(tuple,p)) for p in buy.FAMILY]
    pairs=family+[p for p in combinations_with_replacement(editor.ATOMS,2) if p not in family]
    check(len(pairs)==len(set(pairs))==91,'layouts')
    take=np.array([[editor.ATOMS.index(a) for a in pair] for pair in pairs])
    A,B=(arr[take] for arr in editor.regressors(np.asarray(x),editor.ATOMS))
    y=np.ravel(y)
    sign=int(np.sign(y.mean())) or 1
    obs=y*sign
    centered=(obs-obs.mean())[None,None,:,None]/obs.size
    mat=A.swapaxes(2,3)@(A*centered)+B.swapaxes(2,3)@(B*centered)
    eig=np.linalg.eigh(mat)[1]
    leading=eig[...,-1].copy()
    for i,(a,b) in enumerate(leading):
        if abs((a*b).sum())>.8:
            leading[i,1]=eig[i,1,:,-2]
    other=m.generator(3492+len(x)).normal(0,4.5,(2*len(leading),2,12))
    w=np.concatenate([16*leading,other])
    A,B=(np.concatenate([v]*3) for v in [A,B])
    penalty=np.full(len(w),.06)
    path=[]
    for _ in range(16):
        pred,J=buy.evaluate(A,B,w)
        J-=J.mean(1,keepdims=True)
        residual=pred-obs
        residual-=residual.mean(1,keepdims=True)
        H=J.swapaxes(1,2)@J
        lam=10+penalty*np.trace(H,axis1=1,axis2=2)/24
        i=np.arange(24)
        H[:,i,i]+=lam[:,None]
        right=J.swapaxes(1,2)@residual[...,None]
        proposal=np.clip(w-np.linalg.solve(H,right).reshape(w.shape),-10,10)
        alt=buy.evaluate(A,B,proposal,False)-obs
        alt-=alt.mean(1,keepdims=True)
        before=(residual**2).sum(1)
        after=(alt**2).sum(1)
        accept=after<before
        w[accept]=proposal[accept]
        penalty=np.clip(penalty*np.where(accept,.4,5),.0001,10)
        path.append([int(accept.sum()),float(np.minimum(before,after).min())])
    response=buy.evaluate(A,B,w,False)
    bias=(obs-response).mean(1)
    loss=np.square(response+bias[:,None]-obs).sum(1)
    buy.near(log['path'],path)
    buy.near(log['loss'],loss)
    j=log['index']
    check(j==int(np.argmin(log['loss'])),'minimum')
    stats['seed_order_difference']+=int(j!=int(np.argmin(loss)))
    stats['max_loss_gap']=max(stats['max_loss_gap'],float(max(abs(loss-log['loss']))))
    stats['seed_ties']+=int(np.sum(abs(loss-loss.min())<=1.e-8)>1)
    grid=np.linspace(.75,1.25,101)
    raw=w[j,:,None,:]*grid[:,None]
    code=np.rint(raw).clip(-8,8)
    pick=np.square(raw-code).sum(2).argmin(1)
    result=[[kind,d,code[k,pick[k]].astype(int).tolist()] for k,(kind,d) in enumerate(pairs[j%91])]
    check(result==log['sp'],'integer conversion')
    return result


def guard(x,y,state,trace,stats):
    base=editor.fit(m.emissions(m.BASE,x),y,stats)['sse']
    edited=editor.fit(m.emissions(state,x),y,stats)['sse']
    keep=bool(base<=edited+24*np.log(np.size(y))*160**2)
    expected=dict(base=base,updated=edited,keep=keep,proposal=state)
    check(all(trace[k]==v for k,v in expected.items()),'guard')
    return m.BASE if keep else state


def joint(x,y,arms,log,theta,stats):
    s=seed(x,y,log['ini'],stats)
    check(guard(x,y,s,log['guard'],stats)==arms['seed']['sp'],'guarded seed')
    answer,trace=editor.solve(x,y,theta,stats,start=s)
    check(answer==arms['joint']['sp'] and trace==log['joint'],'six learned revisions')
    cur=list(s)
    fixed=log['joint-loss']
    check(fixed['read']==m.sha([x,y]),'fixed evidence')
    for side,row in zip((0,1)*3,fixed['path'],strict=True):
        f=m.emissions(cur,x)
        head=editor.fit(f,y,stats)
        ypart=np.ravel(y)-f[...,1-side].ravel()*head['h'][2-side]
        choice=editor.proposal(np.asarray(x),ypart,cur[side],theta,editor.ATOMS)
        choice.update(choice=choice['least'],rank=0,risk=choice['low'],score=choice['low'],
                      sp=choice['best'],side=side,before=head)
        # Raw risks already enter the offer commitment. Ignore the duplicate
        # digest issued instead of neural scores in this control.
        check(all(row[k]==v for k,v in choice.items() if k!='scores'),'fixed revision')
        cur[side]=choice['best']
    check(guard(x,y,cur,fixed,stats)==arms['joint-loss']['sp'],'fixed guard')
    for key in ('joint','joint-loss'):
        for item in log[key]['path']:
            stats['raw']+=item['raw']
            stats['distinct']+=item['unique']
    stats['fits']+=1


def summary(x,y,sp,stats):
    f=m.emissions(sp,x).astype(float)
    head=editor.fit(f,y,stats)
    b,*w=head['h']
    vals=[]
    for j in (0,1):
        q=f[...,j].reshape(1,1,-1,1)
        target=np.ravel(y)-f[...,1-j].ravel()*w[1-j]
        vals.append(l.descriptors(q,target.reshape(1,1,-1),
                    np.array([[[b]]]),np.array([[[w[j]]]]))[0].ravel())
    repeated=[0,4,5,6,7,8,9]
    stats['duplicated_residual_gap']=max(stats['duplicated_residual_gap'],
        float(np.max(np.abs(vals[0][repeated]-vals[1][repeated]))))
    return vals[0]+vals[1],head['sse']


def decision(x,y,left,right,coef,stats):
    start,c=summary(x,y,left,stats)
    end,e=summary(x,y,right,stats)
    diff=end-start
    scores={name:float(diff@np.asarray(w)) for name,w in coef.items()}
    scores['sse']=(e-c)/(np.size(y)*160**2)
    return dict(left=left,right=right,scores=scores,delta=diff.tolist(),before=c,after=e)


def local(t,joint_fit,veto,theta,coef,stats):
    check(set(veto['arms'])=={n+s for n in NAMES for s in ('','-cold')},'names')
    check(set(joint_fit['arms'])=={n+s for n in ['seed','joint','joint-loss']
                                   for s in ('','-cold')},'joint names')
    check(veto['logs']['16']['load']==veto['logs']['32']['load'],'one load')
    log={}
    for n,suf in [(16,''),(32,'-cold')]:
        x,y=t['x'][:n],t['y'][:n]
        arms={name:joint_fit['arms'][name+suf] for name in ['seed','joint','joint-loss']}
        joint(x,y,arms,joint_fit['logs'][str(n)],theta,stats)
        a,b=arms['seed'],arms['joint']
        item=veto['logs'][str(n)]
        z=decision(x,y,a['sp'],b['sp'],coef,stats)
        check(z==item['details'] and item['prefix']==m.sha([x,y]),'paired decision')
        mass=m.bill(a['cost'],b['cost'],item['choice'],item['load'])
        check(item['all']==m.bill(mass,*(veto['arms'][name+suf]['compile'] for name in NAMES)),'charges')
        log[n]={}
        for name,score in z['scores'].items():
            arm=veto['arms'][name+suf]
            chosen=b if score<0 else a
            check(all(arm[k]==chosen[k] for k in ('sp','raw','sha')) and arm['fit']==mass,'accepted bytes')
            log[n][name]=int(score<0)
            stats['exact_zero']+=int(score==0)
            stats['near_nonzero']+=int(0<abs(score)<1.e-9)
        log[n]['unique']=int(grade.identity(a['sp'])!=grade.identity(b['sp']))
    return log


def weights():
    tables={}
    for p,r in zip(l.read('practice'),l.read('returns'),strict=True):
        g=p['g']
        theta=editor.checkpoint(Path('work/.cache/intensity/practice'),g)
        check(editor.digest(*theta)==p['snapshots']['1000']['true'] and r['g']==g,'weight source')
        tables[g]=theta,r['fit']
    return tables


def paths():
    w=weights()
    stats=Counter()
    summary_rows={}
    for buyer in ('uniform','design'):
        seq=[m.load(ROOT,s+'-'+buyer) for s in ('buy','joint','veto')]
        rows=[]
        for t,j,v in zip(*seq,strict=True):
            check(t['sha']==v['sha']==j['sha']==m.sha([t['x'],t['y']]),'unlock')
            result=local(t,j,v,*w[t['g']],stats)
            rows.append([t['g'],t['k'],t['sha'],result])
        summary_rows[buyer]=m.sha(rows)
    return dict(stats=dict(stats),decisions=summary_rows)


def paired(before,after):
    diff=np.subtract(after,before)
    return [int(diff.sum()),int((diff>0).sum()),int((diff<0).sum())]


def bound(rows,phase):
    # Keep *one* previously available method fixed on all eight units.
    # A distinct, deliberately privileged action can choose seed or edit per unit.
    def column(name,point=phase):
        return [q[name,point] for q in rows]
    cols={k:column(k) for k in ('seed','joint','joint-loss',*NAMES)}
    cap=[max(a,b) for a,b in zip(cols['seed'],cols['joint'])]
    check(all(all(v<=u for u,v in zip(cap,cols[k])) for k in NAMES),'two offers')
    rivals=sorted(name for name,p in rows[0] if p=='fresh' and name not in NAMES and
                  name.split('/')[-1] not in ('joint','oracle','cut','restore','sham'))
    def top(point):
        v=max((sum(column(k,point)),k) for k in rivals)
        return [v[1],v[0],*paired(column(v[1],point),cap)]
    return dict(hits={k:sum(z) for k,z in cols.items()},ceiling=sum(cap),
        change={k:paired(cols['seed'],cols[k]) for k in ('joint',*NAMES)},
        versus_shift=paired(cols['shift'],cols['true']),
        versus_sse=paired(cols['sse'],cols['true']),
        versus_fixed=top(phase),versus_cold=top('fresh'),
        ceiling_units=cap,true_units=cols['true'])


def grading():
    ledger={}
    stats=Counter()
    caps=Counter()
    for buyer in ('uniform','design'):
        ts=m.load(ROOT,'buy-'+buyer)
        rows=[{} for _ in ts]
        choices=[]
        source=None
        for stage in ('fit','rival','refine','learn','scale','joint','veto'):
            records=m.load(ROOT,stage+'-'+buyer)
            marks=m.load(ROOT,'grade-'+stage+'-'+buyer)
            if stage=='joint':
                source=marks
            for i,(t,v,g) in enumerate(zip(ts,records,marks,strict=True)):
                tag=stage+'/' if stage not in ('joint','veto') else ''
                out=grade.case(t,v,g,stage,caps if not tag else stats)
                for (name,phase),result in out.items():
                    q=result[0]
                    check((tag+name,phase) not in rows[i],'duplicate')
                    rows[i][tag+name,phase]=int(q*2048)
                if stage=='veto':
                    log={}
                    for n,suf in [(16,''),(32,'-cold')]:
                        z=v['logs'][str(n)]['details']
                        log[n]={name:int(z['scores'][name]<0) for name in NAMES}
                        log[n]['unique']=int(grade.identity(z['left'])!=grade.identity(z['right']))
                        for name in NAMES:
                            pick='joint' if log[n][name] else 'seed'
                            for key,value in g['arms'][name+suf].items():
                                before=source[i]['arms'][pick+suf][key]
                                check(all(value[k]==before[k] for k in
                                     ('head','prediction','feature','mask','hits','artifact','prefix')),
                                     'offered grade')
                    choices.append([t['g'],t['k'],t['sha'],log])
        laws={}
        for law in m.LAW:
            ids=[j for j,t in enumerate(ts) if t['k']==law]
            check(len(ids)==8,'law')
            bylaw=[rows[i] for i in ids]
            laws[law]=dict(schedule=[{name:sum(choices[i][3][n][name] for i in ids)
                                     for name in ('unique',*NAMES)} for n in (16,32)],
                            **{k:bound(bylaw,k) for k in PHASES})
        ledger[buyer]=dict(digest=m.sha(choices),laws=laws)
    check(caps['failed']==0,'low-cap offer, use uncapped hits for pure bound')
    return dict(ledger=ledger,offers_and_selectors=dict(caps),comparisons=dict(stats))


if __name__=='__main__':
    import sys
    check(len(sys.argv)==2 and sys.argv[1] in ('paths','grades'),'specify paths or grades')
    print(m.canonical(paths() if sys.argv[1]=='paths' else grading()).decode())
