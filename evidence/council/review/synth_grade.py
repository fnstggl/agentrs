"""Independent all-state VM and exact head replay of candidate deployments."""
from collections import Counter
from functools import lru_cache
import math
from pathlib import Path
import sys
from council.review import pilot_source as s,pilot_orders as orders,pilot_check as grades,pilot_vm as vm
from joints.review.integer_read import Interpreter

check = s.check


@lru_cache(2048)
def topology(raw,appeal,votes,edit):
    """Trace the cut's effective operands, both OR branches and pending writes."""
    v = votes
    if edit=='vote':
        v = (v[0],)*len(v)
    elif edit=='sham':
        v = v[::-1]
    policy = appeal and edit!='history'
    graph = Interpreter(raw)
    calls = graph.instructions
    used = set()
    def unpack(k,op):
        name,args = calls[k]
        check(name==op,'expected '+op)
        used.add(k)
        return args
    def literal(k,n):
        check(unpack(k,'constant')==[n],'literal')
    def duel(g,second):
        q,majority = unpack(g,'gather')
        check(majority.tolist()==[int(i*2>len(v)) for i in range(len(v)+1)],'majority')
        for i in reversed(range(len(v))):
            q,part = unpack(q,'combine')
            signs,table = unpack(part,'gather')
            check(table.tolist()==[int(n>24) for n in range(49)],'comparison table')
            a,b = unpack(signs,'combine')
            u,low = unpack(a,'gather')
            c,high = unpack(b,'gather')
            check(low.tolist()==[*v[i],i] and u==token,'challenger slot')
            check(high.tolist()==[*(24-t for t in v[i]),8+3*second+i],'opponent slot')
            check(unpack(c,'read')==[2 if second and edit!='history' else 1],'duel operand')
        literal(q,0)

    fresh,zero,accept = unpack(graph.output,'select')
    literal(zero,0)
    init,z = unpack(fresh,'compare')
    check(z==zero and unpack(init,'read')==[0],'reset flag')
    same,z,ok = unpack(accept,'select')
    check(z==zero,'tie filter')
    token,leader = unpack(same,'compare')
    check(unpack(token,'input')==[] and unpack(leader,'read')==[1],'leader test')
    test,one,b = unpack(ok,'select')
    a,r = unpack(test,'compare')
    literal(one,1)
    check(one==r,'disjunction')
    primary,alternate = (b,a) if edit=='sham' else (a,b)
    allow,other,z = unpack(alternate,'select')
    flag,c = unpack(allow,'compare')
    check(c==one and z==zero,'appeal routing')
    literal(flag,int(appeal))
    duel(primary,0)
    duel(other,1)
    check(graph.writes[0]==one and graph.writes[2]==token,'pending initial or previous')
    start,initial,update = unpack(graph.writes[1],'select')
    cond,admit,keep = unpack(update,'select')
    check([start,initial,admit,keep]==[fresh,token,token,leader]
          and unpack(cond,'compare')==[accept,one],'leader update')
    unvisited = [op for j,(op,_) in enumerate(calls) if j not in used]
    if edit=='history':
        check(unvisited==['read','write','write','write'],'history cut')
    else:
        check(unvisited==['write']*3,'unused instruction')
    vm.prove(raw,policy,v,edit)
    return policy,v


def unit(tape,site,held,model,observed,name):
    edit = {'clock':'history','sham':'sham','cut':'vote'}.get(name,'intact')
    allow,v = topology(model['raw'],model['appeal'],s.ranks(model['ranks']),edit)
    raw = model['raw']
    x,y = tape['x'],s.flatten(tape['y'])
    past,charge = vm.vm(raw,tuple(map(tuple,x)))
    future,_ = vm.vm(raw,tuple(map(tuple,held['x'])))
    check(past==s.signals(x,allow,v) and future==s.signals(held['x'],allow,v),'VM replay')
    duels,different = s.differences((allow,v),site)
    ok = orders.eligible(model['cost'],5) and orders.eligible(tape['cost'],10)
    caps = ('32',) if name.endswith('-cold') else ('16','32')
    check(set(observed)==set(caps),'head refit set')
    p = bytes(s.flatten(held['p']))
    errors = Counter()
    summary = {}
    for cap in caps:
        n = int(cap)*8
        q,err = grades.compare(observed[cap],raw,past[:n],y[:n],future,p,ok)
        errors |= Counter(err)
        summary[cap] = dict(**q,wrong=duels,mode=site[0]!=allow,equivalent=not different,
                            ineligible=not ok)
    return summary,errors,charge,(allow,v)


def grouped(units):
    table = {}
    for k in s.CASES:
        block = [v for (g,t),v in units.items() if t==k]
        details = {}
        for name,capset in block[0].items():
            details[name] = {}
            for cap in capset:
                rows = [v[name][cap] for v in block]
                stats = {m:math.fsum(r[m] for r in rows)/8 for m in ('q','full','subset','inverse')}
                stats.update({m:sum(r[m] for r in rows) for m in ('wrong','mode','equivalent','ineligible')})
                stats['hits'] = sum(r['q']>=.97 for r in rows)
                stats['strictly_worse_live'] = sum(v['live'][cap]['q']<r['q'] for r,v in zip(rows,block))
                stats['harm_live'] = sum(v['live'][cap]['q']<r['q']-.02 for r,v in zip(rows,block))
                details[name][cap] = stats
        table[k] = details
    return table


def audit(root,name,goals):
    tapes,chosen,judged = (s.read(root,k+'-'+name) for k in ('tapes','ballots','evaluated'))
    rows,peak,errors,counts = {},Counter(),Counter(),Counter()
    costs = []
    unique = set()
    for key,t in tapes.items():
        site = s.world(*key)[:2]
        fit,grade = chosen[key],judged[key]
        check(grade['sha']==fit['sha']==t['sha']==s.digest([t['x'],t['y']]),'paid observations')
        check(set(fit['arms'])==set(grade['arms']) and len(fit['arms'])==14,'arms')
        result = {}
        effective = {}
        for method,m in fit['arms'].items():
            actual = grade['arms'][method]
            q,err,c,g = unit(t,site,goals[key],m,actual,method)
            result[method],effective[method] = q,g
            peak |= Counter(c)
            errors |= Counter(err)
            counts['programs'] += 1
            counts['grades'] += len(q)
            counts['goal_bits'] += 3072*len(q)
            counts['paid_bits'] += sum(int(cap)*8 for cap in q)
            unique.add(m['raw'])
            costs.extend(v['cost'] for v in actual.values())
        for name2 in ('clock','cut','sham','restore'):
            different = s.differences(effective['live'],effective[name2])[1]
            counts[name2+'_different'] += int(different)
            if name2 in ('sham','restore'):
                check(not different and result['live']==result[name2],'equivalent intervention')
        check(fit['arms']['live']['raw']==fit['arms']['restore']['raw'],'restore lock')
        rows[key] = result
    counts['distinct_graphs'] = len(unique)
    counts['state_checks'] = 15650*len(unique)
    return dict(records=s.digest(list(judged.values())),programs=s.digest(list(chosen.values())),
                units=s.digest(list(rows.values())),counts=counts,max_error=errors,maximum=peak,
                costs=orders.timing(costs),scores=grouped(rows))


def run(root,buyers):
    held,_ = orders.held(root)
    return {name:audit(root,name,held) for name in buyers}


if __name__=='__main__':
    print(s.canonical(run(Path('council'),sys.argv[1:] or orders.BUYERS)).decode())
