"""Judge-only evaluation of all distinct saved snapshots after program release."""
from collections import defaultdict
from pathlib import Path
import argparse
import gzip
import json
import math
import numpy as np
if __package__:
    from .read_terminal import JOINT,UNIFORM,kernel,unique,P
    from .read_world import HERE,archive,binary,goals,ols,require,sha,signal,world
else:
    from read_terminal import JOINT,UNIFORM,kernel,unique,P
    from read_world import HERE,archive,binary,goals,ols,require,sha,signal,world


def many(a,words):
    u=np.ascontiguousarray(words,dtype='<i4')
    bank=np.ascontiguousarray(a,dtype='<i4')
    require(1<=len(bank)<=109 and bank.shape==(len(bank),86) and 0<=bank.min() and bank.max()<=4)
    require(u.ndim==2 and 0<len(u)<=64 and u.shape[1]<=16 and 0<=u.min() and u.max()<8192)
    z=np.empty((len(bank),u.size),dtype='<i4')
    kernel().many(len(bank),*u.shape,bank.ctypes.data,u.ctypes.data,z.ctypes.data)
    require(z.min()>=0 and z.max()<=40)
    return z


def scores(paid,y,goal,target):
    intercept=np.array([ols(f,y)for f in paid])
    calibrated=goal*intercept[:,0,None]+intercept[:,1,None]
    points=np.maximum(0.,8.-np.abs(calibrated-target))/8
    return points.mean(1),intercept


def measure(root,work,buyer,expected):
    checked=[]
    rows=json.loads(gzip.decompress((work/(buyer+'.json.gz')).read_bytes()))
    require(sha(rows)==expected and len(rows)==160)
    it=iter(rows)
    inputs=[archive(root,m+'-'+buyer)for m in ('buy','last','grade-last')]
    for t,f,g in zip(*inputs,strict=True):
        require(t['sha']==f['sha']==g['sha'])
        spec,a,b=world(t['g'],t['k'])
        tests=goals(t['g'])
        gold=np.concatenate([signal(spec,u)[0].ravel()for u in tests])
        target=gold*a+b
        for n,tag in ((16,''),(32,'-cold')):
            for kind,methods in (('joint',JOINT),('uniform',UNIFORM)):
                source=next(it)
                require((source['g'],source['k'],source['n'],source['kind'],source['sha'])==
                       (t['g'],t['k'],n,kind,t['sha']))
                bank=np.frombuffer(bytes.fromhex(source['bank']),dtype='<i4').reshape(-1,86)
                reference=f['arms'][kind+'-learning'+tag]
                worklog=reference['work']
                dynamic=int((bank[:,0]>=2).sum())
                mask=unique(bank)
                require(worklog['unique']==int(mask.sum()))
                if dynamic:
                    require(len(bank)==dynamic==109 and worklog['bank']==sha(bank.tobytes()))
                    require(worklog['retained']==sha(mask.tobytes()))
                    for v in bank[mask]:
                        require(np.array_equal(v,P.array(P.decode(v))))
                else:
                    require(len(bank)==1 and np.array_equal(bank[0],P.array(reference['s'])))
                first=np.flatnonzero(mask)
                dedup=bank[mask]
                index={v.tobytes():i for i,v in enumerate(dedup)}
                paid=many(dedup,t['x'])
                goal=np.hstack([many(dedup,u)for u in tests])
                for end in ([16,32] if n==16 else [32]):
                    quality,head=scores(paid[:,:6*end],t['y'][:end],goal,target)
                    best=int(quality.argmax())
                    chosen={}
                    for method in methods:
                        name=kind+'-'+method+tag
                        point=f['arms'][name]
                        score=g['arms'][name][str(end)]
                        j=point['work']['index']
                        i=index[bank[j].tobytes()]
                        require(np.array_equal(P.array(point['s']),bank[j]))
                        require(score['ok'] and abs(score['q']-quality[i])<2.e-11)
                        require(np.max(abs(head[i]-score['head']))<2.e-11)
                        require(goal[i].astype('<i2').tobytes().hex()==score['features'])
                        chosen[method]=dict(index=j,q=score['q'])
                    true=np.flatnonzero(np.all(dedup==P.array(spec),axis=1))
                    checked.append(dict(buyer=buyer,g=t['g'],k=t['k'],kind=kind,
                        n=n,deadline=end,bank=sha(bank.tobytes()),count=len(bank),dynamic=dynamic,
                        distinct=len(dedup),best=int(first[best]),best_q=float(quality[best]),
                        incumbent_q=float(quality[0]),parent_q=float(quality[index[bank[-1].tobytes()]]),
                        true_index=int(first[true[0]]) if len(true) else None,
                        perfect_prediction=bool(np.any(np.all(goal==gold,axis=1))),
                        deployed=chosen))
    return checked


def report(rows):
    panels=defaultdict(list)
    for v in rows:
        if not v['dynamic']:
            continue
        for group in ('all',v['buyer'],v['k']):
            panels[f"{group} {v['kind']} {v['n']} {v['deadline']}"].append(v)
    result={}
    for k,q in panels.items():
        def average(values):
            return round(math.fsum(values)/len(q),10)
        result[k]=dict(n=len(q),mean_count=average(z['distinct']for z in q),
            parent=average(z['parent_q']for z in q),min_loss=average(z['incumbent_q']for z in q),
            ceiling=average(z['best_q']for z in q),perfect=sum(z['perfect_prediction']for z in q),
            true=sum(z['true_index']is not None for z in q),new=sum(12<=z['best']<108 for z in q),
            methods={m:average(z['deployed'][m]['q']for z in q)for m in q[0]['deployed']})
    return dict(rows=len(rows),sha=sha(rows),summary=result)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    p.add_argument('--replay',type=Path,default=Path(__file__).with_name('read_terminal.json'))
    p.add_argument('--banks',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    receipts=json.loads(args.replay.read_bytes())
    rows=[]
    for b in P.BUYERS:
        rows.extend(measure(args.root,args.banks,b,receipts[b]['bank_digest']))
    args.output.write_bytes(gzip.compress(binary(rows),mtime=0))
    print(json.dumps(report(rows),sort_keys=True,separators=(',',':')))
