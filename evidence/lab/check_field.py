"""Independent audit of a complete G2 development recipient.

No buyer, solver, compiler or scorer imports. Reconstruct the observation and
its fee from the logged choice. Fit a fresh majority lamp in each reached
state. Count all length-nine terminal matches by a backward recursion, then
use the greatest output-preserving relation to check all finite words.
"""
import hashlib
import json
from math import isfinite
from random import Random
from .worlds.patchbay import device


def _require(ok, detail):
    if not ok:
        raise ValueError('field audit: '+str(detail))


def _digest(x):
    return hashlib.sha256(json.dumps(x,separators=(',',':')).encode()).hexdigest()


def _decode(code,length):
    out=[]
    for _ in range(length):
        code,letter=divmod(code,4)
        out.append(letter)
    return out


def _graph(g):
    _require(type(g) is list and 0<len(g)<=4096,'state count')
    for r in g:
        _require(type(r) is list and len(r)==4 and
                 all(type(x) is int and 0<=x<len(g) for x in r),'invalid transition')
    return g


def _answer(machine,word):
    s=0
    labels=machine['labels']
    out=[labels[s]]
    for a in word:
        s=machine['graph'][s][a]
        out.append(labels[s])
    return [word,out]


def _labels(g,data):
    votes=[[0]*4 for _ in g]
    for w,y in data:
        s=0
        votes[0][y[0]]+=1
        for a,value in zip(w,y[1:]):
            s=g[s][a]
            votes[s][value]+=1
    return tuple(row.index(max(row)) for row in votes)


def _measure(g,labels,target):
    other=target['graph']
    width=len(other)
    transitions=[tuple(x*width+y for x,y in zip(row,r)) for row in g for r in other]
    equal=[a==b for a in labels for b in target['labels']]
    count=equal
    for _ in range(9):
        count=[count[i]+count[j]+count[k]+count[l] for i,j,k,l in transitions]
    relation=equal
    while relation[0]:
        newer=[ok and relation[i] and relation[j] and relation[k] and relation[l]
               for ok,(i,j,k,l) in zip(relation,transitions)]
        if newer==relation:
            break
        relation=newer
    return count[0]/(4**9),relation[0]


def _edits(base,z):
    graphs=z['graphs']
    old=base['graph']
    _require(old==graphs['fixed'],'base')
    live=[row[:] for row in old]
    seen=set()
    for edit in z['edits']:
        _require(type(edit) is list and len(edit) in (5,9) and edit[-1]=='end','edit grammar')
        op,s,a,v,*_=edit
        _require(all(type(i) is int for i in edit[1:-1]) and 0<=s<len(old)
                 and 0<=a<4 and (s,a) not in seen,'edit address')
        seen.add((s,a))
        if op=='state':
            _require(len(live)==len(old) and v==0 and len(edit)==9,'state insertion')
            v=len(live)
            live.append(edit[4:8])
        else:
            _require(op=='edge' and len(edit)==5,'edge opcode')
        _require(0<=v<len(live) and live[s][a]!=v,'edit destination')
        live[s][a]=v
    _require(live==graphs['live']==graphs['restore'],'edit reconstruction')
    if z['edits']:
        _,s,a,*_=z['edits'][0]
        live[s][a]=old[s][a]
    _require(live==graphs['edge'],'first-edge ablation')


def _budget(z,n):
    bills=z['work']
    _require(z['purchases']==bills['live'].get('words',0),'purchases')
    for arm,b in bills.items():
        _require(all(type(x) is int and x>=0 for x in b.values()),(arm,'counter'))
    for arm in ('live','mask','plain','blind','diverse','shuffle','restart','extra',
                'random','uniform','library','clear','cache','reconstruct','initial'):
        b=bills[arm]
        rounds=dict(extra=12,initial=2,library=0).get(arm,10)
        attempts=128*rounds if rounds else 1+n*4*(n-1)
        _require(b['attempted']==attempts==b['rejected']+b['accepted'] and
                 b.get('rounds',0)==rounds,(arm,'attempts'))
        _require(b['accepted']==(16*rounds or 1),(arm,'retained'))
        forecasts=0
        updates=0
        if arm=='live' or arm in z['alternatives']:
            path=z['path'] if arm=='live' else z['alternatives'][arm]
            purchases=sum(i is not None for i in path)
            _require(b.get('words',0)==purchases and b.get('passive',0)==8-purchases
                     and b['letters']==48 and b['fee']==8,(arm,'cost'))
            forecasts=len(path)*24*16
            updates=(purchases+1)//2
        elif arm in ('cache','clear','reconstruct'):
            updates=(z['purchases']+1)//2
        _require(b['fits']==attempts+updates*16 and b.get('forecasts',0)==forecasts and
                 b['traversals']==b['fits']*96+forecasts*6,(arm,'work'))
        # Every five-letter word contributes six observations including reset.
        if arm=='initial':
            expected=attempts*48
        elif arm in ('live','mask','plain','blind','diverse','shuffle','cache','clear','reconstruct'):
            expected=attempts*76+16*sum(55+14*j for j in range(updates))
        else:
            expected=attempts*104
        _require(b['observed_positions']==expected,(arm,'exposure'))


def verify(trace):
    """Return True only for internally consistent JSON round-tripped full records.
    This checks measurements. Solver provenance and unlogged forecast contents
    cannot be established from the output alone.
    """
    z=trace
    seed=z['seed']
    base,target=device(seed,z['kind'])
    def passive(width,num):
        ids=Random(100*(seed+5)+width).sample(range(4**width),num)
        return [_answer(target,_decode(i,width)) for i in ids]
    initial=passive(5,8)
    tail=passive(7,16)
    offers=Random(seed).sample(range(4096),192)
    _require(set(z['alternatives'])=={'mask','plain','blind','diverse','shuffle'},'paths')
    _require(z['alternatives']['mask']==[None],'masked stop')
    # Rebuild writer order in case the outer JSON document sorted its keys.
    fields=('scores','forecasts','chosen_forecasts','choice','turn','record')
    _require(all(set(e)==set(fields) for e in z['log']),'event fields')
    events=[{k:e[k] for k in fields} for e in z['log']]
    _require(z['forecasts']==_digest(events) and
             [e['choice'] for e in z['log']]==z['path'],'event digest')
    data={}
    for name,path in dict(live=z['path'],**z['alternatives']).items():
        _require(1<=len(path)<=8 and (path[-1] is None or len(path)==8)
                 and all(type(i) is int and 0<=i<24 for i in path if i is not None)
                 and None not in path[:-1],(name,'invalid path'))
        records=initial[:]
        for turn in range(8):
            j=path[turn] if turn<len(path) else None
            if name=='live' and turn<len(path):
                e=z['log'][turn]
                _require(e['turn']==turn and e['record']==_digest(records),'prefix')
                scores=e['scores']
                _require(len(scores)==25 and scores[-1]==0 and all(map(isfinite,scores)),'scores')
                best=scores.index(max(scores)) if max(scores)>0 else None
                _require(best==j,'selected command')
                forecast=e['chosen_forecasts']
                _require((j is None and forecast is None) or
                         (j is not None and len(forecast)==16 and
                          all(len(row)==7 and all(type(y) is int and 0<=y<4 for y in row)
                              for row in forecast)),'forecast shape')
            word=_decode(offers[24*turn+(j or 0)],6)
            records.append(_answer(target,word))
        data[name]=records
    _require(_digest(data['live'])==z['observed'],'observed evidence')
    arms={'live','fixed','restart','extra','library','random','uniform','cache','clear',
          'reconstruct','merge','edge','restore',*z['alternatives']}
    _require(set(z['graphs'])==arms,'missing graph')
    prefixes={tuple(w[:i]) for w,_ in data['live'] for i in range(len(w)+1)}
    m=z['work']['merge']
    merged=z['graphs']['merge']
    changes=sum(u!=v for row,old in zip(merged,base['graph']) for u,v in zip(row,old))
    _require(m['nodes']==len(prefixes)==m['edges']+1 and m['edits']==changes and
             m['new_states']==max(0,len(merged)-len(base['graph'])) and
             m['truncated']==int(m['expansions']>=4600) and
             m['fallback']==int(m['solutions']==0),'merge counts')
    _budget(z,len(base['graph']))
    _edits(base,z)
    cache={}
    def grade(g,rows):
        labels=_labels(g,rows)
        k=(tuple(map(tuple,g)),labels)
        if k not in cache:
            cache[k]=_measure(g,labels,target)
        return cache[k]
    for arm in arms:
        g=_graph(z['graphs'][arm])
        result=z[arm]
        _require(_digest(g)==result['hash'],(arm,'geometry hash'))
        observed=data.get(arm,data['live'])
        for k,rows in [('8',initial),('16',observed),('32',observed+tail)]:
            rate,exact=grade(g,rows)
            _require(rate==result['q'+k] and exact is result['e'+k],(arm,'measurement',k))
    _require(z['graphs']['reconstruct']==z['graphs']['live'],'reconstruction')
    bill=z['verification']
    _require(bill['fits']==bill['calls']==1+3*len(arms) and
             bill['simulations']==48+len(arms)*(48+104+232),'verification counts')
    _require(grade(_graph(z['initial_graph']),initial)[0]==z['initial'],'start quality')
    return True
