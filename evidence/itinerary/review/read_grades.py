"""Independent deployments, pre-choice seals, calibration and eligibility."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
if __package__:
    from . import read_pages as p,read_buy,read_search
else:
    import read_pages as p,read_buy,read_search
check=p.check
METHODS={'base':read_search.BASE,'expanded':('constant',*read_search.BASE[1:]),
         'challenge':('join','identity')}


def constant(t,old,latest,cnt):
    check(t['sha']==old['sha']==latest['sha'],'expanded linkage')
    for n,suffix in ((16,''),(32,'-cold')):
        x,y=t['x'][:n],np.array(t['y'][:n])
        votes=np.bincount(y.ravel(),minlength=4).tolist()
        for k in METHODS['expanded']:
            item=latest['arms'][k+suffix]
            prev=old['arms'].get(k+suffix)
            score=None if prev is None else p.head(p.forecast(prev['spec'],x),y)[1]
            use=score is None or max(votes)>score
            check(item['spec']==([-1,[]] if use else prev['spec']) and
                  item['work']==dict(votes=votes,prior=score,constant=use),'constant comparison')
            if prev is not None:
                check(all(item['cost'][j]>=v for j,v in prev['cost'].items()),'carried costs')
                cnt.update(constant_selected=int(use),constant_checks=1,
                           constant_ties=int(max(votes)==score))


def tally(t,item,paid,features,truth,stored,n,cnt):
    y=np.array(t['y'][:n])
    count=read_search.counts(y,paid[:n])
    h=count.index(max(count))
    output=(features+h)%4
    hits=(output==truth).reshape(2,-1).sum(axis=1)
    total=p.total(item['cost'],stored['fee'])
    p.eligible(stored['execution'])
    ok=t['ok'] and p.eligible(total)
    target=dict(head=h,counts=count,ok=ok,prefix=p.sig([t['x'][:n],t['y'][:n]]),
                artifact=item['sha'],prediction=output.astype('u1').tobytes().hex(),
                feature=p.sig(features.astype('u1').tobytes()),strata=hits.tolist(),
                q=float(hits.sum())/256 if ok else 0.)
    for k,v in target.items():
        check(p.pack(stored[k])==p.pack(v),('record',k))
    cnt.update(grades=1,misses=int(not ok),head_ties=int(count.count(max(count))>1),
               head_cpu=stored['fee']['cpu'],deploy_cpu=stored['execution']['cpu'])
    cnt['max_kib']=max(cnt['max_kib'],total['kib'])
    cnt['max_cpu']=max(cnt['max_cpu'],total['cpu'])
    return target


def audited(t,fit,graded,b,stage,cnt,totals):
    ref,code=read_buy.verify(t,b)
    check(t['sha']==fit['sha']==graded['sha'],'paid linkage')
    x=p.goals(t['g'])
    truth=(p.trajectory(ref,x)[:,-1]+code)%4
    check(graded['truth']==p.sig(truth.astype('u1').tobytes()) and
          graded['pages']==p.sig(x.astype('u1').tobytes()),'fresh linkage')
    p.eligible(graded['cost'])
    check(set(fit['arms'])=={key+s for key in METHODS[stage] for s in ('','-cold')},'methods')
    add=graded['extras']
    if stage=='base':
        check(list(add)==['oracle'] and add['oracle']['spec']==ref,'oracle')
    else:
        check(not add,'extras')
    options=fit['arms']|add
    check(set(options)==set(graded['arms']),'records')
    if stage=='challenge':
        for s in ('','-cold'):
            a,m=options['join'+s],options['identity'+s]
            check(all(a[k]==m[k] for k in p.BRIEF+('prefix',)),'integrity replay')
    blocks=(p.trials(t['x']),x)
    memo={}
    for name,a in options.items():
        method=name.removesuffix('-cold')
        cold=method!=name
        n=32 if cold else 16
        if method!='oracle':
            check(a['prefix']==p.sig([t['x'][:n],t['y'][:n]]),'selection digest')
        key=a['sha']
        if key not in memo:
            first,last=p.execute(a,blocks,cnt)
            memo[key]=(a,first.reshape(-1,2),last)
        prior,paid,out=memo[key]
        check(all(prior[k]==a[k] for k in p.BRIEF),'identical metadata')
        cnt.update(releases=1,fit_cpu=a['cost']['cpu'])
        row=graded['arms'][name]
        check(set(row)==({'32'} if cold else {'16','32'}),'deadlines')
        for s,result in row.items():
            try:
                q=tally(t,a,paid,out,truth,result,int(s),cnt)
            except Exception as e:
                raise ValueError((name,s)) from e
            if method=='oracle':
                check(q['head']==code and q['strata']==[128,128],'reference')
            if method=='identity':
                twin=graded['arms'][name.replace('identity','join')][s]
                check(all(twin[k]==q[k] for k in q if k not in ('ok','q')),'integrity deployment')
            rule='dynamic' if t['k'] in ('Restart','Thread') else 'direct'
            point='fresh' if cold else ('initial' if s=='16' else 'held')
            stat=totals['/'.join((rule,method,point))]
            stat.update(cases=1,hits=int(q['q']*256),perfect=int(q['q']==1),
                        permuted=q['strata'][0]*int(q['ok']),arbitrary=q['strata'][1]*int(q['ok']),
                        paid_exact=int(max(q['counts'])==int(s)*2),
                        true_program=int(a['spec']==ref and q['head']==code),missed=int(not q['ok']))


def run(root,stages):
    data={}
    for stage in stages:
        for buyer in (('isolate',) if stage=='challenge' else p.BUYERS):
            tapes,records,grades=(p.read(root,stem+'-'+buyer)
                                  for stem in ('buy',stage,'grade-'+stage))
            base=p.read(root,'base-'+buyer) if stage=='expanded' else None
            bill=Counter()
            totals=defaultdict(Counter)
            for j,(t,fit,graded) in enumerate(zip(tapes,records,grades,strict=True)):
                try:
                    if base is not None:
                        constant(t,base[j],fit,bill)
                    audited(t,fit,graded,buyer,stage,bill,totals)
                except Exception as err:
                    raise ValueError((stage,buyer,t['g'],t['k'])) from err
            data[stage+'-'+buyer]=dict(stats=bill,sums=totals)
    return data


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=p.ROOT)
    ap.add_argument('--stages',nargs='+',default=['base','expanded'])
    arg=ap.parse_args()
    print(p.pack(run(arg.root,arg.stages)).decode())
