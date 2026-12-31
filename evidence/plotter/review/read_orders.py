"""Replay public purchase rules and invert the two-key code at any release."""
import numpy as np
if __package__:
    from . import read_math as m
else:
    import read_math as m
check=m.check


def validate(t,stats):
    x,y=t['x'],t['y']
    check(len(x)==len(y)==32 and x[:2]==m.OPEN
          and all(type(w) is list and len(w)==(4 if j<2 else 32) and
              all(type(v) is int and 0<=v<b for v in w)
              for a,b in ((x,48),(y,2)) for j,w in enumerate(a)),'query format')
    spec,sign=m.device(t['g'],t['k'])
    raw=m.tape(spec,x)
    check(m.sha([x,y])==t['sha'] and np.array_equal(m.flat(raw)^sign,m.flat(y)) and
          y[0][0]==sign,'paid responses')
    check([t[k] for k in ('orders','moves','keys','replies')]==[32,1032,968,968] and
          t['ok']==m.eligible(t['cost']),'buyer billing')
    stats.update(tapes=1,orders=32,moves=1032,keys=968,replies=968,
                 buy_cpu=t['cost']['cpu'],late=int(not t['ok']))
    return spec,sign


def controls(x,y):
    a=m.flat(y)
    losses=[int(np.count_nonzero(m.flat(m.tape([j,[]],x))!=a)) for j in range(2)]
    return [min(e,a.size-e) for e in losses]


def assignments(key):
    order=[v for v in range(1,48) if v!=key]
    return [tuple(order[k:k+2]) for k in range(0,len(order),2)]


def parse(x,y):
    mode,h=m.open_mode(y)
    if mode!=-1:
        return mode,h,None,2
    clean=np.array(y[2:])^h
    if not len(clean):
        return -1,h,None,2
    if x[2]==m.BASIS:
        key=m.line_choice(clean[0])
        start=3
    else:
        usable=np.flatnonzero(clean[:,20]==0)
        if not len(usable):
            return -1,h,None,len(x)
        key=int(usable[0])+1
        start=2+key
        check(1<=key<=6 and x[2:start]==[[0]*20+[i]+[0]*11 for i in range(1,key+1)],
              'line probes')
    return 3-int(clean[0,13]),h,key,start


def decode(x,y):
    mode,h,key,start=parse(x,y)
    if mode<2:
        return [max(0,mode),[]],dict(tested=0,known=0,basis=0)
    partial=[0]*48
    partial[0],partial[key]=7,1
    table,sha=m.index(mode)
    count=0
    for j,(a,b) in enumerate(assignments(key),start):
        if j>=len(x):
            break
        check(x[j]==m.pair_word(mode,key,a,b),'pair script')
        code=int.from_bytes(np.packbits(np.asarray(y[j])^h).tobytes(),'big')
        check(code in table,'invalid signature')
        partial[a],partial[b]=table[code]
        count+=1
    unused=sorted(set(range(1,49)).difference(partial))
    check(len(unused)==partial.count(0),'repeated step')
    pool=iter(unused)
    return [mode,[v if v else next(pool) for v in partial]],dict(
        basis=key,known=2+2*count,tested=len(table),pairs=count,sign=h,partial=partial,index=sha)


def sequence(t,buyer):
    x,y=t['x'],t['y']
    plans=[(w,'opening') for w in m.OPEN]
    if buyer in ('plain','deck'):
        r=m.rng(93104+t['g']-m.START if buyer=='plain' else 141008)
        for j in range(30):
            plans.append(((r.integers(48,size=32) if buyer=='plain' else r.permutation(48)[:32]).tolist(),None))
        return plans,dict(adapt=0),None
    mode,h=m.open_mode(y[:2])
    lines=pairs=0
    if mode<0:
        if buyer=='one':
            plans.append((m.BASIS,'basis'))
            lines=1
            key=m.line_choice(np.asarray(y[2])^h)
        else:
            check(buyer=='pair','schedule')
            for key in range(1,7):
                plans.append(([0]*20+[key]+[0]*11,'line'))
                lines+=1
                if y[key+1][20]==h:
                    break
            check(y[key+1][20]==h,'off-line')
        mode=3-(y[2][13]^h)
        for a,b in assignments(key):
            plans.append((m.pair_word(mode,key,a,b),'pair'))
            pairs+=1
    deadline=len(plans)
    plans+=[(m.TAIL,'repeat')]*(32-deadline)
    return plans,dict(lines=lines,pairs=pairs),deadline


def replay(t,buyer,log,spec,stats):
    x,y=t['x'],t['y']
    check(log['sha']==t['sha'] and log['additional_moves']==0,'replay')
    m.eligible(log['cost'])
    check(len(t['events'])==32,'event coverage')
    for j,(w,e) in enumerate(zip(x,t['events'])):
        check(e['before']==m.sha([x[:j],y[:j],w]),'pre-reply seal')
    trace={k:v for k,v in t.items() if k not in ('g','k','sha','cost','ok','orders','keys','moves','replies')}
    check(log['trace']==m.sha(trace),'repeat digest')
    stats.update(replay_cpu=log['cost']['cpu'],before=32)
    if buyer=='block':
        return
    plans,work,when=sequence(t,buyer)
    check(work==t['work'] and all(x[j]==w and {k:v for k,v in t['events'][j].items()
          if k!='before'}==({} if buyer in ('plain','deck') else dict(role=role))
          for j,(w,role) in enumerate(plans)),'script and role')
    if when:
        chosen,info=decode(x[:when],y[:when])
        check(m.equivalent(chosen,spec),'completed layout')
        stats.update(completed=1)
        if spec[0]>=2:
            check(info['known']==48 and info['partial']==m.canonical_map(spec[1]),
                  'coordinate normalization')
            stats.update({f'complete_{when}':1})
            for n in (16,32):
                p,log=decode(x[:n],y[:n])
                keyset=log['partial']
                check(all(i==j or not i for i,j in zip(keyset,info['partial'])),'prefix positions')
                check(np.array_equal(m.flat(m.tape(p,x[:n]))^log['sign'],m.flat(y[:n])),
                      'paid completion')
