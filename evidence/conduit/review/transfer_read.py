"""Recipient study. Reconstruct the public ballot and infer its deployment effects."""
import argparse
from collections import Counter
import math
from pathlib import Path
if __package__:
    from . import secondary_math as u
else:
    import secondary_math as u
c,check=u.c,u.check


def socket(g):
    return (u.rng(875000+g).permutation(30).tolist()[:15],
            u.rng(876000+g).permutation(30).tolist())


def equipment(g,k,kind):
    sample,h=c.draw(g,k)
    if not sample[0]:
        return sample,h
    donor,h=c.draw(g-100,k)
    if kind=='stranger':
        return sample,1-h
    src,dest=socket(g)
    hosted={donor[1].index(j):dest[i] for i,j in enumerate(src)}
    remainder=iter(dest[15:])
    p=[hosted[i] if i in hosted else next(remainder) for i in range(30)]
    return [donor[0],p],1-h


def terms(spec,slots):
    m,p=spec
    if not m:
        return []
    edges={p.index(v):(int(m==2 and p.index(v)<12),i) for i,v in enumerate(slots)}
    rows=[]
    for i,first in edges.items():
        layer,e=divmod(i,6)
        target=(e//2+e%2)%3
        for j in (6*(layer+1)+2*target,6*(layer+1)+2*target+1):
            if j in edges:
                rows.append([*first,*edges[j]])
    return sorted(rows)


def packet(message):
    check(type(message) is list and message==sorted(message),'wire order')
    encoded=[]
    seen=set()
    for term in message:
        check(type(term) is list and len(term)==4 and all(type(v) is int for v in term),
              'wire type')
        a,i,b,j=term
        check(0<=b<=a<=1 and 0<=i<15 and 0<=j<15 and i!=j and
              tuple(term) not in seen,'predicate')
        seen.add(tuple(term))
        encoded.append(bytes(term))
    return b''.join(encoded)


def rotate(msg):
    return sorted([[a,(i+1)%15,b,(j+1)%15] for a,i,b,j in msg])


def received(r,expected,src,dest):
    msg=terms(expected,src)
    check(r['slots']==dest[:15] and r['message']==msg and r['wrong']==rotate(msg),
          'binding')
    check(r['wire_bytes']==len(packet(msg))==len(packet(rotate(msg))) and
          r['bytes']==len(c.dump(msg)),'size')
    return msg


def match(msg,target):
    return sum(z in target for z in msg)


def verify_sender(t,fit,prior,stats):
    group=fit['banks']['block-16']
    block=fit['arms']['block-guided']
    src={k:v for k,v in group.items() if k not in ('cost','sha')}
    x,y=t['x'][:16],t['y'][:16]
    u.inspect_bank(group,x,y,stats)
    spec,work=u.pick(group,x,y,prior)
    check(t['sha']==fit['sha']==c.sha([t['x'],t['y']]) and
          y==c.actual(t['g'],t['k'],x).tolist() and block['prefix']==c.sha([x,y]),
          'donor observations')
    check(block['bank']==group['sha']==c.sha(src) and block['work']==work and
          block['spec']==spec and block['sha']==c.sha(block['raw'].encode()),'sender')
    check(block['cost']==c.total(group['cost'],block['build'],block['load']),'donor charge')
    return block


def case(r,grade,kind,sender,prior,stats):
    g,k=r['g'],r['k']
    src,dest=socket(g)
    msg=received(r,sender['spec'],src,dest)
    spec,flip=equipment(g,k,kind)
    target=terms(spec,dest[:15])
    x=c.OPEN+u.rng(834000+g).integers(1<<30,size=(10,8)).tolist()
    y=(c.feature(spec,x)^flip).tolist()
    digest=c.sha([x,y])
    check(r['kind']==kind and (r['x'],r['y'],r['moves'])==(x,y,312)
          and r['sha']==grade['sha']==digest,'tape')
    check(r['sender']==sender['sha'] and r['donor_fit']==sender['cost'] and
          c.eligible(r['cost'])==r['ok'] and r['ok'],'receipt')
    c.eligible(r['encode'])
    group=r['group']
    u.inspect_bank(group,x,y,stats)
    goal=c.goals(g)
    truth=c.feature(spec,goal)^flip
    roster=dict(local=[],delete=[],intact=msg,restore=msg,wrong=rotate(msg))
    check(set(r['arms'])==set(roster)==set(grade['arms']),'recipient roster')
    possibilities=[terms([group['mode'],p],dest[:15]) for p in group['offers']]
    memo={}
    outcome={}
    for key,payload in roster.items():
        arm=r['arms'][key]
        wire=packet(payload)
        check(arm['wire_bytes']==len(wire) and arm['message']==c.sha(wire),'message commitment')
        bonus=[8*match(payload,t) for t in possibilities]
        chosen,work=u.pick(group,x,y,prior,bonus)
        check(arm['prefix']==digest and arm['spec']==chosen and arm['work']==work
              and 8*arm['matched']==bonus[work['index']],'receiver utility')
        check(arm['cost']==c.total(r['search'],arm['build'],r['load']),'fit accounting')
        paid,f=u.run_vm(arm,x,goal,stats,memo)
        judgment=grade['arms'][key]
        check(set(judgment)=={'12'},'deadline')
        mark=judgment['12']
        hits=u.grade(r,arm,12,mark,paid,f,truth,stats)
        outcome[key]=dict(hits=hits,index=work['index'],matches=arm['matched'],head=mark['head'])
    for off,on in [('local','delete'),('intact','restore')]:
        check(r['arms'][off]['raw']==r['arms'][on]['raw'] and outcome[off]==outcome[on]
              and grade['arms'][off]['12']['mask']==grade['arms'][on]['12']['mask'],
              'restoration')
    stats['wire_bytes']+=len(packet(msg))
    stats['json_bytes']+=len(c.dump(msg))
    stats['wire_terms']+=len(msg)
    stats['json_rotated_bytes']+=len(c.dump(rotate(msg)))
    stats['releases']+=5
    stats['moves']+=312
    return dict(g=g,k=k,inject=len(msg),true=match(msg,target),false=match(rotate(msg),target),
                outcome=outcome)


def summarize(rows):
    result={}
    keys=['intact','wrong']
    for k in c.LAWS:
        units=[r for r in rows if r['k']==k]
        out={label:sum(r[label] for r in units) for label in ('inject','true','false')}
        mixed=[r['outcome'] for r in units]
        out['local']=sum(row['local']['hits'] for row in mixed)
        for arm in keys:
            delta=[r[arm]['hits']-r['local']['hits'] for r in mixed]
            out[arm]=dict(hits=sum(r[arm]['hits'] for r in mixed),difference=delta,
                changed=sum(r[arm]['index']!=r['local']['index'] for r in mixed),
                empty_match=sum(r[arm]['matches']==0 for r in mixed),
                matched=sum(r[arm]['matches'] for r in mixed),
                changed_head=sum(r[arm]['head']!=r['local']['head'] for r in mixed))
        result[k]=out
    return result


def report(root):
    prior=u.weights(root)
    stats=Counter()
    senders=[]
    for t,f in zip(c.read(root,'buy-uniform'),c.read(root,'conditional-uniform'),strict=True):
        senders.append(verify_sender(t,f,prior[t['g']],stats))
    records={}
    for b in ('shared','stranger'):
        tapes=u.read(root,'receive-'+b,692300)
        grades=u.read(root,'grade-receive-'+b,692300)
        rows=[]
        counts=Counter()
        for t,z,s in zip(tapes,grades,senders,strict=True):
            rows.append(case(t,z,b,s,prior[t['g']-100],counts))
        charges={k:math.fsum(r[k]['cpu'] for r in tapes) for k in ('encode','cost','donor_fit','search','load')}
        records[b]=dict(count=counts,by_law=summarize(rows),seal=c.sha(rows),cpu=charges)
    return dict(senders=stats,**records)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('conduit'))
    print(c.dump(report(parser.parse_args().root)).decode())
