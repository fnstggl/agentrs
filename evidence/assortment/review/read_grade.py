"""Compare raw releases to independently assembled graphs and histories at every tick."""
import json
from collections import defaultdict
import numpy as np
from lab.graph import Program
from lab.integer_batch import run
if __package__:
    from .read_tapes import (archive, args, check, display, eligible, goals, pack,
                             sha, tally, validate, verify, weights)
else:
    from read_tapes import (archive, args, check, display, eligible, goals, pack,
                            sha, tally, validate, verify, weights)

BASE=('old','one','library','random','climb')
RADIX=7**np.arange(8)
BIT=tuple((w//(1<<i))%2 for i in range(9) for w in range(256))


def assemble(spec):
    validate(spec)
    ops={}
    def op(name,*args):
        k=(name,)+args
        return ops.setdefault(k,len(ops))
    def const(i):
        return op('constant',i)
    token=op('input')
    yes=const(1)
    seen=[op('compare',op('gather',token,BIT[256*j:256*(j+1)]),yes) for j in range(8)]
    total=const(0)
    state=[]
    for seat,row in enumerate(spec[1]):
        r=const(row[7])
        for j in row[6::-1]:
            r=op('select',seen[j],const(j),r)
        if spec[0]:
            state.append(8)
            old=op('read',seat)
            loc=op('combine',token,op('affine',old,256,0))
            keep=op('compare',op('gather',loc,BIT),yes)
            r=op('select',keep,old,r)
            op('write',seat,r)
        total=op('combine',total,op('gather',r,tuple(RADIX.tolist())))
    return dict(initial=state,nodes=list(ops),out=total)


def program(v):
    tree=assemble(v['spec'])
    raw=pack(tree)
    charge=sum(1+(len(z[2]) if z[0]=='gather' else 0) for z in tree['nodes'])
    check(raw==v['raw'].encode() and v['sha']==sha(raw) and len(raw)==v['bytes'],'bytes')
    check((v['charge'],v['nodes'],v['cells'])==(charge,len(tree['nodes']),len(tree['initial'])))
    check(charge<=65536 and v['nodes']<=256 and v['cells']<=32)
    vm=Program.load(v['raw'])
    check(vm.dump().encode()==raw)
    return vm


def evaluate(v,x):
    vm=program(v)
    p=tally(v['spec'],x)
    digits=p@RADIX
    check(np.array_equal(run(vm,x),digits),'VM')
    for i in (0,len(x)-1):
        check(vm.run(list(map(int,x[i])))==digits[i].tolist(),'scalar')
    return p[:,-1]


def head(raw,y):
    n=len(y)
    gaps=[np.abs(np.asarray(y)[:,(np.arange(8)+i)%8]-raw[:n]).sum().item() for i in range(8)]
    return min(range(8),key=gaps.__getitem__),gaps


def row_score(t,v,a,n,paid,f,gold):
    y=t['y'][:n]
    h,loss=head(paid,y)
    prediction=display(f,h)
    eligible(a['execution'])
    ok=t['ok'] and eligible(v['cost'],a['fee'])
    overlap=6-np.abs(prediction-gold).sum(axis=1)//2
    splits=overlap.reshape(2,128).sum(1).tolist()
    expected=dict(head=h,errors=loss,prefix=sha([t['x'][:n],y]),artifact=v['sha'],ok=ok,
                  q=sum(splits)/1536 if ok else 0.,feature=sha(f.astype('u1').tobytes()),
                  prediction=prediction.astype('u1').tobytes().hex(),strata=splits)
    for key,val in expected.items():
        check(a[key]==val,key)
    return ok,h,sum(splits)


def match_law(s,truth):
    if s[0]!=truth[0]:
        return False
    if s[0]:
        return sorted(s[1])==sorted(truth[1])
    menus=np.arange(1,256)[:,None]
    return np.array_equal(tally(s,menus),tally(truth,menus))


def audit(root,key):
    stage,d=key.split('-',1)
    data=archive(root,'buy-'+d)
    fits=archive(root,key)
    records=archive(root,'grade-'+key)
    totals=defaultdict(lambda:[0,0,0,0])
    programs=grades=bad=head_changes=0
    maxcpu=maxrss=maxcharge=0
    for t,b,r in zip(data,fits,records):
        verify(d,t)
        check(b['sha']==r['sha']==t['sha'])
        eligible(r['cost'])
        spec,h=weights(t['g'],t['k'])
        x=goals(t['g'])
        gold=display(tally(spec,x)[:,-1],h)
        check(r['pages']==sha(x.astype('u1').tobytes()) and r['truth']==sha(gold.astype('u1').tobytes()))
        ex=r['extras']
        check(set(ex)==({'oracle'} if stage=='base' else set()))
        if stage=='base':
            check(ex['oracle']['spec']==spec)
        if stage in ('base','flow'):
            methods=BASE if stage=='base' else ('flow',)
            check(set(b['arms'])=={m+s for m in methods for s in ('','-cold')})
        releases=b['arms']|ex
        check(set(releases)==set(r['arms']) and len(releases)==len(ex)+len(b['arms']))
        cache={}
        for m,v in releases.items():
            cold=m.endswith('-cold')
            start=32 if cold else 16
            if m not in ex:
                check(v['prefix']==sha([t['x'][:start],t['y'][:start]]),'freeze')
            check(set(r['arms'][m])==({'32'} if cold else {'16','32'}))
            if v['sha'] not in cache:
                paid=evaluate(v,np.asarray(t['x']))
                field=evaluate(v,x)
                cache[v['sha']]=(paid,field,match_law(v['spec'],spec))
            else:
                program(v)
            programs+=1
            paid,field,exact=cache[v['sha']]
            if m.startswith('identity'):
                other=m.replace('identity',b['audit'])
                check(b['arms'][other]['raw']==v['raw'])
            if m not in ex:
                log=v.get('work',{})
                for journal in (log,log.get('fallback',{})):
                    if 'hits' in journal and 'direct' in journal:
                        check(journal['hits']==np.minimum(display(paid[:start],h),t['y'][:start]).sum())
            for ns,a in r['arms'][m].items():
                ok,rot,hits=row_score(t,v,a,int(ns),paid,field,gold)
                if m=='oracle':
                    check(hits==1536 and rot==h and a['errors'][h]==0)
                if ns=='32' and not cold:
                    head_changes+=int(rot!=r['arms'][m]['16']['head'])
                grades+=1
                bad+=int(not ok)
                maxcharge=max(maxcharge,v['charge'])
                maxcpu=max(maxcpu,v['cost']['cpu']+a['fee']['cpu'])
                maxrss=max(maxrss,v['cost']['kib'],a['fee']['kib'])
                if t['k'] in ('Static','Sticky'):
                    u=totals[(t['k'],m,ns)]
                    for j,z in enumerate((hits*int(ok),int(hits==1536),int(exact),int(rot!=h))):
                        u[j]+=z
    return dict(programs=programs,grades=grades,ineligible=bad,head_changes=head_changes,
                peak_kib=maxrss,fit_head_maxcpu=maxcpu,charge_max=maxcharge,
                changed={' '.join(k):v for k,v in sorted(totals.items())})


if __name__=='__main__':
    a=args()
    print(json.dumps({d:audit(a.root,d) for d in a.schedules},indent=2,sort_keys=True))
