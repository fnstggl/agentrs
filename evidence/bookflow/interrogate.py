"""Constructive identification for the public 12-row ledger interface. No draws or host."""
from itertools import permutations
from math import perm
import json

KEYS=range(8)
FLAGS=range(1,8)


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def row(values=0,on=()):
    handles=[values]*8 if isinstance(values,int) else list(values)
    return handles+[int(i in on) for i in range(8)]


def tape(rows):
    result=rows+[row() for _ in range(12-len(rows))]
    check(len(result)==12 and all(len(x)==16 and all(type(v) is int and
          0<=v<(4 if i<8 else 2) for i,v in enumerate(x)) for x in result),'tape')
    return result


def bits(v,i):
    return (v>>i)&1


def value(digits):
    return sum(v<<i for i,v in enumerate(digits))


def first_event(columns,signals):
    return next((x for x,v in zip(columns,signals) if v),columns[-1])


def initial():
    return tape([row(on=s) for j in range(1,7) for s in ([j],FLAGS)])


def coarse(y):
    if all(y):
        return dict(kind='invert')
    if all(y[1::2]):
        return dict(kind='wire',w=first_event(list(FLAGS),y[::2]))
    if y[2]:
        g=[j for j in range(2,7) if not y[2*j-1]]
        return dict(kind='status',options=g or [1,7])
    # A zero reply vector leaves keep or balance with w=7.
    return dict(kind='balance',w=first_event(list(FLAGS),y[1::2]))


def coding(exclude):
    return {v:i for i,v in enumerate(x for x in FLAGS if x not in exclude)}


def refine(z):
    if z['kind']=='status':
        candidates=z['options']
        labels=coding(candidates)
        rows=[row(on=FLAGS),row(on=[1])]
        for j in range(3):
            rows.append(row(on=[v for v in FLAGS if bits(labels.get(v,7),j)]))
    elif z['kind']=='balance':
        others=list(coding([z['w']]))
        rows=[row(on=[z['w']]) for _ in range(2)]+[row(on=[x]) for x in others[:-1]]
    else:
        rows=[]
    result=tape(rows)
    result[-1][8]=1  # Both input states are observed even for keep and invert.
    return result


def classify(z,y):
    if z['kind']=='status':
        candidates=z['options']
        g=candidates[0] if len(candidates)==1 or not y[2] else 7
        i=value(y[3:6])
        w=next(v for v in FLAGS if v!=g and coding(candidates).get(v,7)==i)
        return dict(kind='status',g=g,w=w)
    if z['kind']=='balance':
        if not y[1]:
            return dict(kind='keep')
        others=list(coding([z['w']]))
        return dict(z,g=first_event(others,[1-v for v in y[3:8]]))
    return z


def mark(z):
    return [z['w']] if z['kind']=='balance' else [z['w'],z['g']]


def addresses(z):
    ys=[row(1,mark(z))]
    ys.extend(row([bits(x,j) for x in KEYS]) for j in range(3))
    for j,k in enumerate((0,2,3)):
        ys.extend([row([k if bits(x,j) else 1 for x in KEYS],mark(z)),row(k)])
    return tape(ys)


def read_addresses(z,y):
    return dict(z,q=value(y[1:4]),b=value(y[5:10:2]))


def accounting(z):
    g,w,b=z['g'],z['w'],z['b']
    codes=coding([g,w])
    ys=[row(on=[g,w]+[x for x in codes if bits(codes[x],j)]) for j in range(3)]
    # Read the final subtractor bit on key zero while marking key one.
    ys.extend([row([int(x==b) for x in KEYS],[w]),row(2,[w]),row(3,[w])])
    for j in range(3):
        ys.extend([row([(j+1)*bits(x,j) for x in KEYS],[g]),row(j+1)])
    return tape(ys)


def read_accounting(z,y):
    options=list(coding([z['g'],z['w']]))
    return dict(z,u=options[value(1-v for v in y[1:4])],
                c=value(1-v for v in y[7:12:2]))


def available(z):
    return [v for v in FLAGS if v not in (z['g'],z['w'],z.get('u'))]


def columns(z):
    return [x for x in KEYS if x not in (z['q'],z['b'])]


def links(z):
    ys=[row(1,mark(z))]
    for i,x in enumerate(columns(z)[:-1]):
        k=[int(j==x) for j in KEYS]
        k[z['q']]=int(i>0)  # Read address one before performing the next write.
        ys.extend([row(k,available(z)),row(0)])
    return tape(ys+[row(1)])


def read_links(z,y):
    options=columns(z)
    return dict(z,a=first_event(options,y[2:11:2]),
                p=first_event(options,[1-v for v in y[3:12:2]]))


def enable(z):
    ys=[row(1,mark(z))]
    for j in available(z)[:-1]:
        ys.extend([row([int(x==z['a']) for x in KEYS],[j]),row(0)])
    return tape(ys)


def finish(z,y):
    f=first_event(available(z),y[2::2])
    if z['kind']=='balance':
        return ('balance',z['q'],z['p'],z['a'],z['b'],z['c'],f,z['g'],z['w'],z['u'])
    return ('status',z['q'],z['p'],z['a'],z['b'],f,z['g'],z['w'])


def identify(ask):
    """The only argument is an oracle mapping one legal public tape to 12 replies."""
    z=coarse(ask(initial()))
    z=classify(z,ask(refine(z)))
    if z['kind']=='wire':
        return ('wire',z['w'])
    if z['kind'] in ('keep','invert'):
        return (z['kind'],)
    z=read_addresses(z,ask(addresses(z)))
    if z['kind']=='balance':
        z=read_accounting(z,ask(accounting(z)))
    z=read_links(z,ask(links(z)))
    return finish(z,ask(enable(z)))


def literal(rule,rows):
    """Finite proof fixtures only. Read the prefix directly, without a database."""
    kind=rule[0]
    if kind in ('keep','invert'):
        return [x[8]^int(kind=='invert') for x in rows]
    if kind=='wire':
        return [x[8+rule[1]] for x in rows]
    q,p,a,b=rule[1:5]
    f,g,w=rule[5:8] if kind=='status' else rule[6:9]
    out=[]
    for i,x in enumerate(rows):
        past=rows[:i]
        key=next((v[a] for v in reversed(past) if v[8+f] and v[p]==x[q]),x[q])
        if kind=='status':
            bit=next((v[8+w] for v in reversed(past) if v[8+g] and v[b]==key),0)
        else:
            c,u=rule[5],rule[9]
            last=max((j for j,v in enumerate(past) if v[c]==key and v[8+g]),default=0)
            bit=int(sum(v[8+w]-v[8+u] for v in past[last:] if v[b]==key)>0)
        out.append(x[8]^bit)
    return out


def twin_witness(p,g,w):
    # Both twins experience an F0 collision. The second and third replies reverse.
    return tape([row([int(i==p) for i in KEYS],[g,w]),row(0),row(1)])


def blind(g,w):
    # Every column has a different signature, but only when the write gates are off.
    return tape([row(0,[g,w])]+[row([bits(i,j) for i in KEYS]) for j in range(3)])


def proof():
    control=[('keep',),('invert',)]+[('wire',w) for w in FLAGS]
    for spec in control:
        check(identify(lambda x:literal(spec,x))==spec,'control')
    count=dict(controls=len(control),flag_assignments=0,key_assignments=0)
    for kind in ('status','balance'):
        size=4+int(kind=='balance')
        # Exhaust the flag domain with canonical keys. No draw, hidden assignment
        # file or pilot observation is used by this finite factorization check.
        for flags in permutations(FLAGS,size-1):
            spec=(kind,*range(size),*flags)
            check(identify(lambda x:literal(spec,x))==spec,'flag tuple')
            count['flag_assignments']+=1
        # Conversely exhaust all keys with one valid allocation of flag roles.
        flags=tuple(range(1,size))
        for k in permutations(KEYS,size):
            spec=(kind,*k,*flags)
            check(identify(lambda x:literal(spec,x))==spec,'key tuple')
            count['key_assignments']+=1
            q,p,a,b=k[:4]
            other=(kind,q,b,a,p,*k[4:],*flags)
            demo=twin_witness(p,2,3)
            check(literal(spec,demo)[:3]==[0,1,0] and literal(other,demo)[:3]==[0,0,1],
                  'twin separation and F0 collision')
            hidden=blind(2,3)
            check(len(set(zip(*(x[:8] for x in hidden))))==8,'key signatures')
            check(literal(spec,hidden)==literal(other,hidden),'silent address variation')
    return dict(checked=count,classes=dict(commissioning=perm(7,2)+perm(7,3)+9,
                status=perm(8,4)*perm(7,3),balance=perm(8,5)*perm(7,4),
                controls=9),max_tapes=dict(status=5,balance=6,controls=2))


if __name__=='__main__':
    print(json.dumps(proof(),sort_keys=True))
