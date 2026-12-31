"""Apply the same generic input binding and cold test to partial and complete packets."""
import sys
import json
from lab.averaging import build
from lab.graph import Program
from .records import FIRST,measure,require,archive,canonical,digest,read
from .port import model,prices,history
from .solve import forecast,selection
import numpy as np

START = FIRST+1000


def wire(spec,p):
    """Relabel all digit-gather references in the saved computation."""
    require(sorted(p)==list(range(27)),'permutation')
    data = json.loads(build(**spec).dump())
    digits = [j for j,node in enumerate(data['nodes']) if node[0]=='gather' and len(node[2])==512]
    require(len(digits)==27,'digits')
    roles = {r:digits[p[i]] for i,r in enumerate(digits)}
    for op in data['nodes']:
        if op[0]=='combine':
            op[1],op[2] = roles.get(op[1],op[1]),roles.get(op[2],op[2])
    return Program(data).dump()


def plus(a,b):
    return dict(cpu=a['cpu']+b['cpu'],wall=a['wall']+b['wall'],kib=max(a['kib'],b['kib']))


def payloads(a,b):
    require(len(a)==len(b)==27 and sorted(a)==sorted(b)==list(range(27)),'packet size')
    return dict(intact=a,rotate=a[1:]+a[:1],unrelated=b,restore=bytes(bytearray(a)))


def proposal(s,x,y,p):
    raw = wire(s,p)
    miss = int(np.count_nonzero(forecast(s,x)!=y))
    return dict(spec=s,raw=raw,sha=digest(raw.encode()),wrong=miss)


def cold(x,y,p):
    truth = np.array(y)
    if truth[0,0]:
        truth = 7-truth
    options = {}
    for method in ('stars','library','wide'):
        spec,work = selection(x,y,method)
        options[method] = dict(proposal(spec,x,truth,p),work=work)
    return truth,options,min(options,key=lambda m:options[m]['wrong'])


def adapt(packet,x,y,p,rule,base):
    spec = model(rule['kind'],list(packet)) if 'order' in rule else rule
    a = proposal(spec,x,y,p)
    use = a['wrong']<=base['wrong']
    return a if use else base,a,dict(packet=digest(packet),adopt=use,error=a['wrong'])


def install(t,source,misleading):
    p = t['binding']
    x = [[[v[j] for j in p] for v in w] for w in t['x']]
    y = t['y']
    history(x,y,6)
    require(t['sha']==digest(canonical([t['x'],y])) and t['prices']==prices(6),'receiver data')
    (truth,options,pick),fee = measure(cold,x,y,p)
    base = options[pick]
    arms = {m:dict(a,cost=fee) for m,a in options.items()}
    arms.update(none=dict(base,cost=fee),deleted=dict(base,cost=fee))
    checks = {}
    for n in ('16','32'):
        real,wrong = (bytes.fromhex(d['packets'][n]['data']) for d in (source,misleading))
        for label,payload in payloads(real,wrong).items():
            (chosen,always,info),cost = measure(adapt,payload,x,truth,p,options['stars']['spec'],base)
            m = n+'-'+label
            arms[m] = dict(chosen,cost=plus(fee,cost))
            arms[m+'-always'] = dict(always,cost=plus(fee,cost))
            checks[m] = dict(info,cost=cost)
        require(arms[n+'-intact']['raw']==arms[n+'-restore']['raw'],'restoration')
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=arms,checks=checks,cold=pick,fee=fee)


if __name__=='__main__':
    tapes,packets = read('receiver-orders',START),read('messages',START)
    if sys.argv[1]=='solve':
        archive('receiver-fit',lambda g,k:install(tapes[g,k],packets[g,k],
            packets[START+((g-START)^1),k]),first=START)
    else:
        from .recipient_grade import assess
        fits,goals = read('receiver-fit',START),read('receiver-goals',START)
        archive('receiver-results',lambda g,k:assess(tapes[g,k],goals[g,k],fits[g,k]),first=START)
