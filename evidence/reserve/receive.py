"""Local binding and routing. No access to a donor rule, scorer or display."""
import sys
import numpy as np
from lab.reservation import execute
from .rival import solve
from .solve import emit,longer
from .exchange import plus
from .port import history,prices
from .records import FIRST,read,archive,measure,require,digest,canonical,eligible

NEXT = FIRST+1000


def physical(kind,jobs,binding):
    new = [None]*24
    for j,row in zip(binding,jobs,strict=True):
        new[j-1] = row
    return emit(kind,new)


def cold(x,y,binding,strong=False):
    require(sorted(binding)==list(range(1,25)),'role map')
    inverse = [0]+[binding.index(i)+1 for i in range(1,25)]
    reply = [[inverse[q] for q in w] for w in x]
    method = longer if strong else solve
    z = method(reply,y)
    return physical(z['kind'],z['jobs'],binding),z['work']


def receive(packet,x,y,binding):
    # The transmitted bytes enter at exactly this boundary.
    width = len(packet)//24
    require(width in (1,2) and width*24==len(packet),'packet')
    rows = [list(packet[i:i+width]) for i in range(0,len(packet),width)]
    require(x[2][0]==x[2][1]>0,'first duplicate')
    law = 'single' if width==1 else ('fill' if y[2][1]!=y[0][0] else 'reserve')
    return physical(law,rows,binding)


def loss(model,x,y):
    return int(((execute(model['raw'],x[3:])^y[0][0])!=np.asarray(y[3:])).sum())


def check_gate(packet,x,y,binding,early,scratch):
    bound = receive(packet,x,y,binding)
    miss = loss(bound,x,y)
    before = loss(early,x,y)
    take = miss<before
    return (bound if take else scratch),bound,dict(adopt=take,miss=miss,before=before,
                                                   packet=digest(packet),bytes=len(packet))


def send_choices(payload,wrong):
    width = len(payload)//24
    turn = width*7
    require(len(payload)==len(wrong),'unmatched donor width')
    return {'intact':payload,'rotate':payload[turn:]+payload[:turn],
            'unrelated':wrong,'restored':bytes(bytearray(payload))}


def bind(t,packets,decoy):
    x,y,binding = t['x'],t['y'],t['binding']
    history(x,y,6)
    require(t['sha']==digest(canonical([x,y])) and t['prices']==prices(6),'recipient history')
    (early,z),cost3 = measure(cold,x[:3],y[:3],binding)
    (base,w),cost6 = measure(cold,x,y,binding)
    (larger,u),high = measure(cold,x,y,binding,True)
    arms = {'none':dict(base,cost=cost6),'deleted':dict(base,cost=cost6),'longer':dict(larger,cost=high)}
    candidate = {}
    for method,v in packets.items():
        p = bytes.fromhex(v['data'])
        bad = bytes.fromhex(decoy[method]['data'])
        for name,message in send_choices(p,bad).items():
            (graph,raw,decision),extra = measure(check_gate,message,x,y,binding,early,base)
            bill = plus(plus(cost3,cost6),extra)
            key = method+'-'+name
            arms[key] = dict(graph,cost=bill)
            arms[key+'-always'] = dict(raw,cost=bill)
            candidate[key] = dict(decision,cost=extra)
        require(arms[method+'-intact']['raw']==arms[method+'-restored']['raw'],'reinsert')
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=arms,early=dict(early,cost=cost3),
                selection=candidate,search=dict(early=z,scratch=w,larger=u))


def grade(t,f,goal):
    from .grade import assess
    require(t['sha']==f['sha']==digest(canonical([t['x'],t['y']])),'same tape')
    require(all((r['g'],r['k'])==(t['g'],t['k']) for r in (f,goal)),'matched')
    arms = {}
    for name,record in f['arms'].items():
        ok = eligible(t['cost'],10) and eligible(record['cost'])
        val,fee = measure(assess,record['raw'],t['x'],t['y'],goal,ok)
        arms[name] = dict(val,cost=fee)
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=arms)


if __name__=='__main__':
    a = read('recipient-orders',NEXT)
    if sys.argv[1]=='fit':
        p = read('messages',NEXT)
        archive('recipient-fit',lambda g,k:bind(a[g,k],p[g,k]['packets'],
                p[NEXT+((g-NEXT)^1),k]['packets']),first=NEXT)
    else:
        f = read('recipient-fit',NEXT)
        q = read('recipient-goals',NEXT)
        archive('recipient-results',lambda g,k:grade(a[g,k],f[g,k],q[g,k]),first=NEXT)
