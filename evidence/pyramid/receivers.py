"""Create separate installations and project only canonical role operands."""
from random import Random
import sys
from .host import evaluate,goals,world
from .port import pack_word,unpack,prices,OPEN
from .records import FIRST,canonical,digest,read,archive,require,measure
from .stars import choose
from lab.averaging import build

START = FIRST+1000


def packet(a):
    s = a['spec']
    require(build(**s).dump()==a['raw'] and digest(a['raw'].encode())==a['sha'],'operands')
    p = s.get('order',list(range(27)))
    grouped = [tuple(sorted(p[j:j+3])) for j in range(0,27,3)]
    blocks = sorted(sorted(grouped[j:j+3]) for j in range(0,9,3))
    return bytes(i for g in blocks for v in g for i in v)


def send(g,k,d,t):
    require(t['sha']==d['sha'],'purchase')
    packets = {}
    for n,key in [(16,'rival'),(32,'rival-cold')]:
        a = d['arms'][key]
        require(a['prefix']==digest(canonical([t['x'][:n],t['y'][:n]])),'origin')
        msg,fee = measure(packet,a)
        packets[n] = dict(data=msg.hex(),cost=fee,source=a['sha'],discovery=a['cost'],
                          size=len(msg),purchase=prices(n))
    return dict(g=g,k=k,packets=packets)


def receiver(g,k):
    s,sign = world(g-1000,k)
    r = Random(g)
    while True:
        p = r.sample(range(27),27)
        if all(i!=j for i,j in enumerate(p)):
            break
    if 'order' in s:
        s = dict(s,kind='carry' if s['kind']=='drop' else 'drop')
    def answer(u):
        return evaluate((s,1-sign),[[row[i] for i in p] for row in u])
    return p,answer


def buy(g,k):
    p,answer = receiver(g,k)
    def orders():
        x,y = [],[]
        pub = []
        log = []
        for n in range(6):
            w = OPEN[n] if n<2 else choose(x,y)[0]
            physical = [[v[p.index(i)] for i in range(27)] for v in w]
            tokens = pack_word(physical)
            log.append(digest(canonical([pub,y,tokens])))
            pub.append(unpack(tokens))
            y.append(answer(pub[-1]))
            x.append(w)
        return pub,y,log
    (x,y,log),cost = measure(orders)
    return dict(g=g,k=k,binding=p,x=x,y=y,log=log,sha=digest(canonical([x,y])),cost=cost,prices=prices(6))


def held(g,k):
    p,answer = receiver(g,k)
    x = goals(g)
    y,cost = measure(lambda:[answer(u) for u in x])
    return dict(g=g,k=k,binding=p,x=x,y=y,cost=cost)


if __name__=='__main__':
    if sys.argv[1]=='send':
        d,t = read('simple-rival'),read('tapes-rival')
        archive('messages',lambda g,k:send(g,k,d[g-1000,k],t[g-1000,k]),first=START)
    else:
        archive('receiver-orders',buy,first=START)
        archive('receiver-goals',held,first=START)
