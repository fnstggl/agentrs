"""Six-byte two-row transfer. Conditional application and donor accounting."""
from collections import Counter,defaultdict
from pathlib import Path
import json
import sys
import time
import numpy as np
if __package__:
    from . import reserve_read as a
else:
    import reserve_read as a
w,vm,tape=a.w,a.vm,a.tape
check,sha=a.check,a.sha


def rotate(rows):
    return [[(v+5)%12 for v in rows[(i-5)%12]] for i in range(12)]


def actual(g,k):
    (mode,base),flag=w.world(g,k)
    random,code=w.world(g+1000,k)
    if not mode:
        return random,code
    return [mode,rotate(base[:2]+random[1][2:])],1-flag


def material(spec):
    mode,rows=spec
    if not rows:return b''
    out=[]
    for row in rows[:2]:
        out.extend(sorted(row) if mode in (1,2) else [row[0],*sorted(row[1:])])
    return bytes(out)


def distract(buf):
    return bytes([0,1,*range(3,12),2][v] for v in buf)


def inject(buf,pool):
    check(len(buf) in (0,6),'length')
    if not buf:return pool
    source=(np.asarray(list(buf))+5).reshape((2,3))%12
    check(all(5+i not in line and len(set(line))==3 for i,line in enumerate(source)),'slots')
    return [[mode,rows[:5]+source.tolist()+rows[7:] if mode else rows] for mode,rows in pool]


def audit(root):
    buy,fit,grade,receipts=(w.archive(root,s) for s in
                            ('buy-balanced','base-balanced','grade-base-balanced','reuse'))
    measures=Counter()
    group=defaultdict(Counter)
    seals=[]
    donors=[]
    for t,f,z in zip(buy,fit,grade,strict=True):
        tape.verify(t,'balanced')
        check(t['sha']==f['sha']==z['sha'],'source')
        d=f['arms']['minimum']
        check(d['prefix']==sha([t['x'][:16],t['y'][:16]]),'source prefix')
        vm.machine(d)
        pool,work=a.starts(tuple(t['x'][:16]),tuple(t['y'][:16]))
        costs=a.loss(pool,t['x'][:16],t['y'][:16])
        check(pool[costs.index(min(costs))]==d['s'],'donor decision')
        if 'runs' in work:
            check(work['runs']==d['work']['work'],'donor visits')
        donors.append(material(d['s']))
    for i,r in enumerate(receipts):
        g,k=r['g'],r['k']
        recipient=g+1000
        truth,flip=actual(g,k)
        t=r['tape']
        x=tape.fixed('balanced',recipient)[0][:16]
        expected=a.record(truth,flip,x)
        check(t==dict(expected,cost=t['cost'],ok=w.eligible(t['cost'])),'recipient paid')
        y=t['y']
        trial=a.Auditor(recipient,truth,flip)
        job=[(z.tolist(),trial.truth[j*128:j*128+128].tolist()) for j,(_,z) in enumerate(trial.goals)]
        check(r['goals']==sha(job),'fresh target')
        pool,work=a.starts(tuple(x),tuple(y))
        check(work==r['proposals'],'recipient visits')
        off=(i+5)%40
        for label,j in [('source',i),('other',off)]:
            donor=fit[j]['arms']['minimum']
            source=r[label]
            fee=grade[j]['arms']['minimum']['16']['fee']
            check(source==dict(buy=buy[j]['cost'],fee=fee,artifact=donor['sha'],fit=donor['cost'],
                               stripping=source['stripping'],bytes=len(donors[j])),'source costs')
            w.eligible(source['stripping'])
        expected_messages=dict(intact=donors[i],restored=donors[i],absent=b'',deleted=b'',
                               wrong=distract(donors[i]),misleading=donors[off])
        check(set(r['arms'])==set(expected_messages),'conditions')
        if donors[i]:
            visible=any(list(box)!=sorted(box) for box in (donors[i][:3],donors[i][3:]))
            measures['visible_lag']+=int(visible)
            if visible:
                check(fit[i]['arms']['minimum']['s'][0]==3,'unsorted')
                measures['visible_lag_correct']+=int(k=='Lag')
            measures['lag_sent']+=int(fit[i]['arms']['minimum']['s'][0]==3)
        for label,buf in expected_messages.items():
            item=r['arms'][label]
            check(bytes.fromhex(item['message'])==buf,'wire')
            candidates=inject(buf,pool)
            scores=a.loss(candidates,x,y)
            j=scores.index(min(scores))
            check(item['work']==dict(costs=scores,bank=sha(candidates),selected=j,minimum=scores[j]),'proposal rank')
            check(candidates[j]==item['body']['s'],'winner')
            charge=a.total(r['fit'],item['binding'])
            check(item['charge']==charge,'receiver cost')
            cost=trial.score(item['body'],x,y,item['score'],charge,t['ok'])
            cell=group[k+'/'+label]
            cell['cpu']+=cost['cpu']
            cell['bits']+=a.hits(item)
            cell['boards']+=sum(item['score']['exact']) if item['score']['ok'] else 0
            cell['late']+=int(not item['score']['ok'])
            cell['wire_bytes']+=len(buf)
            cell['paid_loss']+=scores[j]
            cell['same_wire']+=int(buf==donors[i])
            cell['same_release']+=int(item['body']==r['arms']['intact']['body'])
            cell['same_outputs']+=int(item['score']['prediction']==r['arms']['intact']['score']['prediction'])
            cell['intact_wins']+=int(a.hits(r['arms']['intact'])>a.hits(item))
            cell['intact_harms']+=int(a.hits(r['arms']['intact'])<a.hits(item))
            for source in (r['other' if label=='misleading' else 'source'],):
                if label!='absent':
                    cell['donor_cpu']+=sum(source[q]['cpu'] for q in ('buy','fit','fee','stripping'))
        for left,right in [('absent','deleted'),('intact','restored')]:
            p,q=(r['arms'][k] for k in (left,right))
            check(p['body']==q['body'] and p['score']['prediction']==q['score']['prediction'],'restoration')
        measures['source_bytes']+=len(donors[i])
        measures['empty']+=int(not donors[i])
        measures['grades']+=len(trial.seals)
        measures['ties']+=trial.ties
        measures['moves']+=t['moves']
        measures['vm_pairs']+=len(trial.scores)
        measures['recipient_cpu']+=t['cost']['cpu']
        seals.append(trial.seals)
    return dict(measures=measures,by_law=group,seal=sha(seals))


if __name__=='__main__':
    start=time.process_time()
    root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('quorum')
    print(json.dumps(audit(root),sort_keys=True,separators=(',',':')))
    print('reuse CPU seconds',time.process_time()-start,a.starts.cache_info(),file=sys.stderr)
