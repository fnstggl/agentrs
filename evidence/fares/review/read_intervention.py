"""Check selected edits by recomputing all 216 utilities and the graded clock ledgers."""
from collections import Counter
import argparse
import json
from pathlib import Path
import numpy as np
if __package__:
    from .read import score
    from .read_world import HERE,archive,eligible,labels,require,sha,targets,world
    from .read_machine import inspect
else:
    from read import score
    from read_world import HERE,archive,eligible,labels,require,sha,targets,world
    from read_machine import inspect


def swap(spec,i,j):
    if i<0:
        require(spec[0]<2 and i==j==-1)
        return spec
    change=labels(spec)
    require(0<=i<j<24 and change[i]!=change[j])
    change[i],change[j]=change[j],change[i]
    return [spec[0],0,sorted(np.flatnonzero(change==g).tolist()for g in range(4))]


def pick(spec,matrix):
    if spec[0]<2:
        return [(-1,-1,0)]*2
    before=labels(spec)
    left,right=np.triu_indices(24,1)
    test=before[left]!=before[right]
    i,j=left[test],right[test]
    variants=np.tile(before,(217,1))
    ids=np.arange(216)
    variants[ids,i]=before[j]
    variants[ids,j]=before[i]
    utility=((variants[:,left]==variants[:,right])*matrix[left,right]).sum(1,dtype='i8')
    loss=utility[-1]-utility[:-1]
    cut=int(loss.argmax())
    sham=min((p for p in range(216)if p!=cut),key=lambda p:abs(int(loss[p])))
    return [(int(i[p]),int(j[p]),int(loss[p]))for p in (cut,sham)]


def check(t,fit,original,item,stats):
    body=fit['arms']['guide']
    targets0=body['s']
    marker=item['marks']
    require(t['sha']==fit['sha']==original['sha']==item['sha']==marker['sha'])
    require((marker['g'],marker['k'])==(t['g'],t['k'])and not marker['extras'])
    require(set(item['arms'])==set(marker['arms'])=={'cut','sham','restored'})
    eligible(marker['cost'])
    matrix=np.frombuffer(bytes.fromhex(body['work']['value']),'<i2').reshape(24,24)
    cut,sham=pick(targets0,matrix)
    bound=targets0[0]>=2
    stats['selections']+=1
    stats['structural']+=int(bound)
    stats['nonpositive_cut']+=int(bound and cut[2]<=0)
    stats['sham_positive']+=int(sham[2]>0)
    stats['sham_zero']+=int(bound and sham[2]==0)
    tests,clean,code=targets(t['g'],*world(t['g'],t['k']))
    require(code==marker['goals']==original['goals'])
    row={}
    for method,(i,j,drop)in [('cut',cut),('sham',sham),('restored',cut)]:
        v=item['arms'][method]
        s=swap(targets0,i,j)
        if method=='restored':s=swap(s,i,j)
        require(v['s']==s and v['prefix']==body['prefix'])
        require(v['work']==dict(i=i,j=j,predicted=drop,source=body['sha']))
        changed=method!='restored'and bound
        require((v['raw']!=body['raw'])==changed)
        require(all(body[k]==v[k] for k in ('nodes','bytes','cells','charge')))
        require(all(v['cost'][k]>=body['cost'][k]for k in ('cpu','wall','kib')))
        nums,paid,raw=inspect(v,t['x'],tests)
        stats['state_inputs']+=nums
        grades=marker['arms'][method]
        require(set(grades)=={'16','32'})
        record={}
        for d in (16,32):
            q=grades[str(d)]
            a=original['arms']['guide'][str(d)]
            h,value,e=score(t,v,q,d,paid,raw,clean,stats)
            if not changed:require((q['features'],h,value)==(a['features'],a['head'],a['q']))
            if d==16:
                stats[method+'_behavior']+=int(q['features']!=a['features'])
            record[str(d)]=value
        row[method]=record
    require(item['arms']['restored']['sha']==body['sha'])
    return row


def audit(root,b):
    data=zip(*(archive(root,z+'-'+b)for z in ('buy','guided','grade-guided','cuts')),strict=True)
    stats=Counter()
    records=[]
    for t,f,q,r in data:
        outcomes=check(t,f,q,r,stats)
        records.append([t['g'],t['k'],t['sha'],outcomes])
    effects={}
    for k in ('Issue','Extend'):
        for n in ('16','32'):
            subset=[row for _,rule,_,row in records if rule==k]
            a,b0,c=[np.array([s[tag][n]for s in subset])for tag in ('restored','cut','sham')]
            effects[k+' '+n]=dict(intact=float(a.mean()),cut=float(b0.mean()),sham=float(c.mean()),
                                 gained=int((a>b0).sum()),lost=int((a<b0).sum()),near=int((abs(a-c)<=.01).sum()))
    return dict(stats=stats,digest=sha(records),effects=effects)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    p.add_argument('buyers',nargs='+')
    a=p.parse_args()
    print(json.dumps({b:audit(a.root,b)for b in a.buyers},sort_keys=True,indent=2))
