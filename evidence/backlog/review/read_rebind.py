"""Check all first binding releases and evaluator-only candidate grades.

Use the original independent D01 readers. The recorded gains are inputs.
This is separate from the checks on the learner and its training.
"""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from backlog.review import read_math as m,read_deploy as d,read_model as r

check=m.check
METHODS='live identity initial n100 n1000 repeated exchange median'.split()


def unit(t,old,rebind,grades,front,cnt,diagnostic):
    check(t['sha']==old['sha']==rebind['sha']==grades['sha']==front['sha'],'lineage')
    check(set(rebind['arms'])=={k+s for k in METHODS for s in ('','-cold')},'roster')
    check(set(front['rows'])=={'16','32'},'frontier deadlines')
    m.eligible(front['cost'])
    output=d.unit(t,rebind,grades,'rebind',cnt)
    for stage in ('initial','held','fresh'):
        check(output['live',stage]==output['identity',stage],'replay')
        cnt[stage+'_ae']+=output['live',stage][0]
        cnt[stage+'_perfect_rules']+=output['live',stage][-1]
    goal=m.goals(t['g'],t['k'])
    block=d.exercise(t,goal)
    for n in (16,32):
        suffix='-cold' if n==32 else ''
        actors={k:rebind['arms'][k+suffix] for k in METHODS}
        live=actors['live']
        prior=old['arms']['live'+suffix]
        log=prior['work']
        idx=log['index']
        cnt.update(bypass=int(log['bypass']),prefixes=1,byte_changes=int(prior['sha']!=live['sha']))
        check(all(live[k]==actors['identity'][k] for k in live if k!='cost'),'repeat bytes')
        for item in actors.values():
            work=item['work']
            check(work['learned']==log and work['features']==live['work']['features'] and
                  all(len(bytes.fromhex(work[k]))==32 for k in ('continuous','features')),
                  'fixed routing')
            matrix=np.asarray(work['weights'])
            check(matrix.shape==(18,14) and matrix.dtype.kind=='i' and np.all(matrix[:,0]==0)
                  and np.all(abs(matrix)<=2),'binding admissibility')
            desired=prior['spec'] if log['bypass'] else r.parse(matrix,idx)
            check(desired[0]==prior['spec'][0] and desired[2:]==prior['spec'][2:],'policy')
            artifact=r.bytecode(desired)
            check(all(item[k]==artifact[k] for k in d.BRIEF),'rebind release')
        weights=np.array(live['work']['weights'])
        candidates=front['rows'][str(n)]
        check(len(candidates)==18,'size')
        errors=defaultdict(list)
        for j,row in enumerate(candidates):
            encoded=r.bytecode(r.parse(weights,j))
            check(row['sha']==encoded['sha'] and
                  set(row['grades'])==({'32'} if n==32 else {'16','32'}),'program digest')
            paid,raw=d.evaluate(encoded,block,{},cnt)
            digest=m.sig(raw.astype('i1').tobytes())
            cnt['counterfactual_programs']+=1
            for cap,actual in row['grades'].items():
                x=int(cap)
                pos,neg=m.products(paid[:x],t['y'][:x])
                sign=1 if pos>=neg else -1
                error=int(abs(sign*raw-goal[2]).sum())
                check(actual==[sign,error,digest],'counterfactual')
                errors[cap].append(error)
                cnt['counterfactual_grades']+=1
        for cap,loss in errors.items():
            grade=grades['arms']['live'+suffix][cap]
            if not log['bypass']:
                check(candidates[idx]['sha']==live['sha'] and
                      candidates[idx]['grades'][cap]==[grade[k] for k in ('head','ae','feature')],
                      'actual and frontier')
            if t['k'] in ('Hold','Undo'):
                bucket=t['k']+'/'+r.prefix_key(n,cap)
                best=min(loss)
                diagnostic[bucket].update(cases=1,bypass=int(log['bypass']),best=best,
                   emitted=grade['ae'],selected=loss[idx],met_best=int(best*20<=98304),
                   missed_target_given_possible=int(best*20<=98304<grade['ae']*20),
                   missed_best=int(loss[idx]!=best))


def run(root,buyers):
    result={}
    for b in buyers:
        files=[m.read(root,f+'-'+b) for f in ('buy','learned','rebind','grade-rebind','refront')]
        diag=defaultdict(Counter)
        cnt=Counter()
        for row in zip(*files,strict=True):
            try:
                unit(*row,cnt,diag)
            except Exception as error:
                raise ValueError((b,row[0]['g'],row[0]['k'])) from error
        result[b]=dict(stats=cnt,ceiling=diag)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--buyers',nargs='+',default=m.BUYERS)
    args=p.parse_args()
    print(m.pack(run(args.root,args.buyers)).decode())
