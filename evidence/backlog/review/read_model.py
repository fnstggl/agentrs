"""Backlog release audit. Run python -B -m backlog.review.read_model.

Use read_deploy's causal evaluator and D01 interpreters. Condition on proposed
gains, reported ranks and historical timing. Verify stored proposals against
the signed paid likelihood before contrasting fresh outcomes. The frontier
is an evaluator-only calculation and has no buyer, fit time or release role.
"""
import argparse
from collections import Counter,defaultdict
from itertools import product
from math import log
from pathlib import Path
import numpy as np
if __package__:
    from . import read_math as m, read_deploy as d, read_fit as fit
else:
    import read_math as m, read_deploy as d, read_fit as fit

check=m.check
MODELS='live identity initial n100 n1000 repeated scramble blind draw in_sample halves hold paired'.split()
DENIAL=list(product((0,2,3),(0,3,4),(0,4)))
EDIT=('intact','cut','sham','restore')


def bytecode(spec):
    """Build the restricted ordered D01 instruction stream from its operands."""
    m.valid(spec)
    key,gain,writes,read=spec
    prog=[]
    known={}
    def op(*instruction):
        if instruction not in known:
            known[instruction]=len(prog)
            prog.append(instruction)
        return known[instruction]
    x=op('input')
    zero,one=op('constant',0),op('constant',1)
    values=gain if gain else [(-5 if i==key and i else 5) for i in range(14)]
    table=tuple(k for z in values for k in (-z,z))+(0,0)
    incoming=op('gather',x,table)
    if not gain:
        answer=incoming
    else:
        op('write',0,incoming)
        lookup=[zero,*[op('read',j) for j in range(4)]]
        arrival,rejection=(op('compare',x,op('constant',v)) for v in (29,28))
        total=zero
        for i,(scale,no,yes) in enumerate(zip(read,*writes,strict=True),1):
            prev=lookup[i+1]
            if scale:
                contribution=prev if scale==1 else op('affine',prev,scale,0)
                total=op('combine',total,contribution)
            off=op('select',rejection,lookup[no],prev)
            op('write',i,op('select',arrival,lookup[yes],off))
        positive=op('compare',op('gather',x,(0,1)*15),one)
        answer=op('select',positive,total,op('affine',total,-1,0))
    init=[0]*4 if gain else []
    raw=m.pack(dict(nodes=prog,initial=init,out=answer))
    charge=len(prog)+sum(len(v[-1]) for v in prog if v[0]=='gather')
    return dict(raw=raw.decode(),sha=m.sig(raw),spec=spec,nodes=len(prog),cells=len(init),
                bytes=len(raw),charge=charge)


def parse(bank,k):
    p=bank[k,:14]
    check(np.all(p==np.round(p)) and p[0]==0 and np.max(abs(p))<=2,'queue loads')
    return [-1,p.astype(int).tolist(),[list(DENIAL[k]),[1,2,3]],[2,1,1]]


def offer_check(tape,v,n,cnt):
    suffix='-cold' if n==32 else ''
    x=np.array(tape['x'][:n])
    y=np.array(tape['y'][:n])
    bank=np.asarray(v['banks'][str(n)],dtype='<f8')
    check(bank.shape==(18,33) and np.isfinite(bank).all(),'bank shape')
    digest=m.sig(bank.tobytes())
    fixed,prior=fit.control(x,y.ravel())
    log_n=lambda p:log(p)/y.size-log(10.)
    profile=[]
    candidates=[]
    for j in range(18):
        program=parse(bank,j)
        candidates.append(program)
        profile.append(max(m.products(m.trajectory(program,x,y),y)))
    check(np.allclose(list(map(log_n,profile)),bank[:,14],atol=1e-11,rtol=0),'bank likelihood')
    bypass=prior>max(profile)
    for method in MODELS:
        item=v['arms'][method+suffix]
        r=item['work']
        j=r['index']
        check(r['bank']==digest and r['control']==fixed[0] and r['bypass']==bypass and
              abs(r['baseline']-log_n(prior))<1e-11 and len(r['scores'])==18 and
              j==int(np.argmax(r['scores'])),'release index')
        proposal=bytecode(fixed if bypass else candidates[j])
        check(all(item[k]==proposal[k] for k in d.BRIEF),'generated release')
    live=v['arms']['live'+suffix]
    again=v['arms']['identity'+suffix]
    check({k:d0 for k,d0 in live.items() if k!='cost'}==
          {k:d0 for k,d0 in again.items() if k!='cost'},'live-replay')
    cnt.update(banks=1,paid_scores=18,bypass=int(bypass),replay=1)
    cnt['bypass_'+tape['k']]+=int(bypass)
    return candidates


def prefix_key(n,s):
    return 'fresh' if n==32 else ('held' if s=='32' else 'initial')


def learned(tape,v,grades,cnt):
    check(set(v['arms'])=={k+s for k in MODELS for s in ('','-cold')} and
          set(v['banks'])=={'16','32'},'model roster')
    for n in (16,32):
        offer_check(tape,v,n,cnt)
    q=d.unit(tape,v,grades,'learned',cnt)
    for stage in ('initial','held','fresh'):
        check(q['live',stage]==q['identity',stage],'same deployment')
        cnt['live_'+stage+'_ae']+=q['live',stage][0]
        cnt['live_'+stage+'_exact']+=q['live',stage][-1]
        cnt['live_'+stage+'_target']+=q['live',stage][6]
    for suffix in ('','-cold'):
        for j,a in grades['arms']['live'+suffix].items():
            b=grades['arms']['identity'+suffix][j]
            check(all(a[k]==b[k] for k in a if k not in ('fee','execution')),'identity')


def frontier(tape,v,grades,F,cnt,summary):
    check(tape['sha']==v['sha']==grades['sha']==F['sha'] and
          set(F['rows'])=={'16','32'},'frontier link')
    goal=m.goals(tape['g'],tape['k'])
    block=d.exercise(tape,goal)
    gold=goal[-1]
    for n in (16,32):
        suffix='-cold' if n==32 else ''
        bank=np.array(v['banks'][str(n)],dtype='<f8')
        snapshots=F['rows'][str(n)]
        check(len(snapshots)==18,'frontier size')
        points=('16','32') if n==16 else ('32',)
        scores=defaultdict(list)
        for j,row in enumerate(snapshots):
            z=bytecode(parse(bank,j))
            check(z['sha']==row['sha'] and set(row['grades'])==set(points),'frontier bytes')
            paid,f=d.evaluate(z,block,{},cnt)
            digest=m.sig(f.astype('i1').tobytes())
            for s in points:
                cap=int(s)
                p,q=m.products(paid[:cap],tape['y'][:cap])
                h=1 if p>=q else -1
                cost=int(np.abs(gold-h*f).sum())
                check(row['grades'][s]==[h,cost,digest],'frontier outcome')
                scores[s].append(cost)
                cnt.update(graded=1)
        for s in points:
            for method in MODELS:
                record=v['arms'][method+suffix]
                r=record['work']
                grade=grades['arms'][method+suffix][s]
                if not r['bypass']:
                    chosen=snapshots[r['index']]
                    check(grade['artifact']==chosen['sha'] and
                          [grade[k] for k in ('head','ae','feature')]==chosen['grades'][s],
                          'released candidate')
            if tape['k'] in ('Hold','Undo'):
                gap=summary[tape['k']+'/'+prefix_key(n,s)]
                r=v['arms']['live'+suffix]['work']
                selected=scores[s][r['index']]
                emitted=grades['arms']['live'+suffix][s]['ae']
                best=min(scores[s])
                gap.update(cases=1,bypass=int(r['bypass']),best=best,selected=selected,
                           emitted=emitted,missed_best=int(selected!=best),
                           met_best=int(best*20<=16*gold.size),
                           missed_target_given_possible=int(best*20<=16*gold.size<emitted*20))


def edit(original,kind):
    key,loads,writes,read=original
    if key!=-1 or kind=='intact':
        return original
    denied=writes[0].copy()
    slot=2 if kind=='sham' else 0
    denied[slot]=0 if denied[slot] else slot+2
    return [key,loads,[denied,writes[1]],read]


def surgery(tape,v,grades,s,rows,cnt,summary):
    live=v['arms']['live']
    check(set(s['arms'])==set(EDIT),'surgery roster')
    dynamic=live['spec'][0]==-1
    cnt.update(dynamic=int(dynamic),controls=int(not dynamic))
    for method in EDIT:
        arm=s['arms'][method]
        if method=='restore':
            parent=s['arms']['cut']
            old=parent['spec']
            if dynamic:
                den=[live['spec'][2][0][0],*old[2][0][1:]]
                spec=[-1,old[1],[den,old[2][1]],old[3]]
            else:
                spec=old
        else:
            parent=live
            spec=edit(live['spec'],method)
        expected=bytecode(spec)
        check(all(arm[k]==expected[k] for k in d.BRIEF),'surgery bytes')
        check(arm['charge']==live['charge'] and arm['prefix']==live['prefix'] and
              arm['work']['source']==live['sha'] and
              arm['cost']==m.total(parent['cost'],arm['work']['edit']),'surgery price')
        check((arm['sha']!=live['sha'])==(dynamic and method in ('cut','sham')),'mutation')
    d.unit(tape,s,rows,'surgery',cnt)
    for point,g in grades['arms']['live'].items():
        for method in EDIT:
            q=rows['arms'][method][point]
            if not dynamic or method in ('intact','restore'):
                check(all(q[k]==g[k] for k in q if k not in ('fee','execution','ok','q')),
                      'behavioral restoration')
            elif dynamic:
                a=s['arms'][method]
                changed=int(m.signature(live['spec'],g['head'])!=m.signature(a['spec'],q['head']))
                hit=int(q['prediction']!=g['prediction'])
                check(changed or not hit,'semantic change')
                summary[method+'/'+tape['k']+'/'+point].update(
                    cases=1,semantic=changed,different=hit,sign=int(g['head']!=q['head']),
                    harm=int(q['ae']>g['ae']),benefit=int(q['ae']<g['ae']),
                    increase=q['ae']-g['ae'])


def run(root,buyers,stages):
    report={}
    for b in buyers:
        files=['buy','learned','grade-learned']
        if 'frontier' in stages:
            files.append('frontier')
        if 'surgery' in stages:
            files.extend(['surgery','grade-surgery'])
        data=[m.read(root,f+'-'+b) for f in files]
        results={s:Counter() for s in stages}
        for records in zip(*data,strict=True):
            src=dict(zip(files,records))
            t,v,g=records[:3]
            try:
                if 'learned' in stages:
                    learned(t,v,g,results['learned'])
                if 'frontier' in stages:
                    r=src['frontier']
                    m.eligible(r['cost'])
                    frontier(t,v,g,r,results['frontier'],results.setdefault('ceiling',defaultdict(Counter)))
                if 'surgery' in stages:
                    surgery(t,v,g,src['surgery'],src['grade-surgery'],results['surgery'],
                            results.setdefault('effect',defaultdict(Counter)))
            except Exception as error:
                raise ValueError((b,t['g'],t['k'])) from error
        report[b]=results
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--buyers',nargs='+',default=m.BUYERS)
    p.add_argument('--stages',nargs='+',default=['learned','frontier','surgery'])
    args=p.parse_args()
    print(m.pack(run(args.root,args.buyers,args.stages)).decode())
