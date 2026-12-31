"""Independent reach and credit on the deployed grouping banks."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
if __package__:
    from .read_world import HERE,archive,eligible,labels,losses,require,sha,targets,world
    from .read_pool import outputs
else:
    from read_world import HERE,archive,eligible,labels,losses,require,sha,targets,world
    from read_pool import outputs


def packed(s):
    return np.r_[s[:2],labels(s)].astype('u1')


def rate(t,models,n,paths,y):
    paid=outputs(models,t['x'][:n]).astype('i8')
    outcomes=outputs(models,paths[0])
    raw=np.column_stack((outcomes,outputs(models,paths[1])))
    wanted=np.array(t['y'][:n])
    costs=np.array([losses(wanted,paid*f).sum(1)for f in (1,-1)])
    sign=1-2*costs.argmin(axis=0)
    hits=2048-losses(sign[:,None]*raw,y).sum(1)
    return sign,hits,raw,(paid!=abs(wanted)).sum(1)


def examine(t,f,grade,a,n,stats):
    q=t['g']
    spec,sign=world(q,t['k'])
    goals,y,_=targets(q,spec,sign)
    truth=packed(spec)
    stub='-cold'if n==32 else ''
    v=f['arms']
    base=v['guide'+stub]
    ref=grade['arms']['guide'+stub][str(n)]
    out={}
    require(set(a)=={k.removesuffix('-cold')for k in v})
    for name,item in a.items():
        tag=name+stub
        row=v[tag]
        mark=grade['arms'][tag][str(n)]
        work=row['work']
        payload=bytes.fromhex(work['proposals'])
        bank=np.frombuffer(payload,'u1').reshape(-1,26)
        head,hits,feature,miss=rate(t,np.vstack((bank,packed(row['s']))),n,goals,y)
        require(mark['head']==int(head[-1]) and mark['hits']==int(hits[-1]))
        require(mark['features']==feature[-1].tobytes().hex())
        loss=miss[:-1]
        require(loss.tolist()==work['errors'])
        winners=hits[:-1]
        exact=bool(np.any((bank==truth).all(1)))
        found=bool(np.any((bank[:,0]>=2)&(bank[:,2:]==truth[2:]).all(1))) if spec[0]>=2 else exact
        different=base['s']!=row['s']
        require((base['sha']!=row['sha'])==different)
        same=mark['features']==ref['features']
        maximum=int(winners.max())
        unique=len(set(k.tobytes()for k in bank))
        recovery=maximum if mark['ok']else 0
        record=dict(exact=exact,groups=found,head=head.tolist(),attainable=recovery,
            conditional=int(winners[loss==loss.min()].max()),maximum=np.flatnonzero(winners==maximum).tolist(),
            hits=hits.tolist(),unique=unique,deployed=mark['q'],different=different,behavior=not same,
            sha=sha(payload),ticks=(n*8+256*(12+16))*len(hits))
        require(record==item,'attainable record')
        out[name]=record
        stats['bank_receipts']+=1
        stats['bank_entries']+=len(winners)
        stats['marks_plus_entries']+=len(hits)
        stats['examiner_ticks']+=record['ticks']
        stats['exact_charge_reversals']+=int(np.count_nonzero(head<0))
        stats['beyond_best']+=int(hits[-1]>maximum)
        stats['different_without_behavior']+=int(same and different)
        # Generation is shared between independently ranked arm names in each solve.
        if name not in ('rank','rerank','peak-guide'):
            generation=8*n*(len(bank)+(0 if name=='alone'else work['work'][0]-work['work'][1]))
            stats['generation_ticks']+=generation
            stats['actual_solver_calls']+=1
            stats['actual_trials']+=work['work'][0]
            stats['actual_draws']+=int(not work['stop'])
        if name!='peak-guide':
            steps=sum(len(u[1])for u in work['edits'])
            projection=(len(work['subset'])+217*steps)*96*(12+16)
            stats['projection_ticks']+=projection
            stats['actual_projections']+=1
        if name=='disabled' and different:
            s,v0=base['s'],row['s']
            if min(s[0],v0[0])>=2:
                stats['regroup'if s[2]!=v0[2]else 'change_clock_only']+=1
            elif max(s[0],v0[0])>=2:
                stats['switch_family']+=1
            else:
                stats['switch_simple']+=1
    for left,right in [('guide','rank'),('guide','identity'),('disabled','rerank'),('alone','peak-guide')]:
        require(out[left]['sha']==out[right]['sha'])
    return out


def audit(root,b):
    z=zip(*(archive(root,p+'-'+b)for p in ('buy','guided','grade-guided','attain')),strict=True)
    stats=Counter()
    entries=[]
    groups={}
    for t,f,g,a in z:
        require(t['sha']==a['sha']==g['sha']==f['sha'])
        for n,amount in ((16,'16'),(32,'32')):
            receipt=a['scores'][amount]
            eligible(receipt['cost'])
            rows=examine(t,f,g,receipt['rows'],n,stats)
            entries.append([t['sha'],n,sha(rows)])
            if t['k'] not in ('Issue','Extend'):continue
            k=t['k']+' '+amount
            tally=groups.setdefault(k,Counter())
            l,d=rows['guide'],rows['disabled']
            high=l['attainable']-d['attainable']
            q=l['deployed']-d['deployed']
            tally['hindsight']+=high/16384
            tally['deployed']+=q/8
            tally['positive_hindsight']+=int(high>0)
            tally['positive_deployed']+=int(q>0)
            tally['changed']+=int(d['behavior'])
            tally['new_bank']+=int(l['sha']!=d['sha'])
    return dict(stats=stats,groups=groups,digest=sha(entries))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    p.add_argument('buyers',nargs='+')
    a=p.parse_args()
    print(json.dumps({b:audit(a.root,b)for b in a.buyers},sort_keys=True,indent=2))
