"""Read locked editor purchases and deployments, without calling the buyers or judge."""
from collections import Counter
from functools import lru_cache
import gzip
import json
from itertools import product
from math import isfinite
from pathlib import Path
from random import Random
import sys
from lab.aliases import build

if __package__:
    from . import reference as r, verify_checks as v
else:
    import reference as r, verify_checks as v

check=r.check
BUYERS=('fixed','committee','pooled')
ARMS=('snapshot','library','single','random','profile','full','posterior','oracle')
LOCK={'16':(16,16),'frozen':(16,32),'cold':(32,32)}
COPY=[[0,1],[1,0,0],[1]]
N=1247400


def read(folder,stage,buyer):
    raw=gzip.decompress((folder/f'{stage}-{buyer}.json.gz').read_bytes())
    rows=json.loads(raw)
    check(raw==r.canonical(rows),'canonical archive')
    check([(z['buyer'],z['g'],z['k']) for z in rows]==
          list(product([buyer],range(96100,96108),r.KINDS)),'order or coverage')
    return rows


def over(cost):
    cpu,elapsed,rss=(cost[k] for k in ('cpu','wall','kib'))
    check(all(isfinite(z) and z>=0 for z in (cpu,elapsed)) and type(rss) is int and rss>0,'cost')
    return cpu>60 or rss>4*1024**2


def fixed():
    mix=[x for x in range(4096) if bin(x).count('1')==6]
    order=Random(430).sample(mix,14)
    return v.OPEN+[COPY]*2+[[[1,0,a],[i,1],[1-i]] for a in order for i in (0,1)]


def tape(entry):
    g,k,b=(entry[q] for q in ('g','k','buyer'))
    d=entry['data']
    x,y=d['x'],d['y']
    check(len(x)==len(y)==32 and x[:2]==v.OPEN and
          all(type(a) is int and a in (0,1) for a in y),'measurements')
    check(d['hash']==r.sha([x,y]),'transcript')
    check(r.canonical(d['prices'])==r.canonical({str(n):r.price(x[:n]) for n in (16,32)}),'price')
    spec=v.source(g,k)
    clean=[r.inspect(spec,w)[1] for w in x]
    u=Random(g+610000)
    check(y==[a^int(u.random()*16<1) for a in clean],'noisy response')
    if b=='fixed':
        check(x==fixed() and not d['events'] and d['work']=={'settings_drawn':14},'fixed order')
    else:
        check(len(d['events'])==32,'events')
        if b=='committee':
            check(d['work']==dict(full_pairs=32*N,committee=1024,questions=30*514),'committee work')
            for i,e in enumerate(d['events']):
                p=e['p']
                check(len(p)==8 and min(p)>=0 and abs(sum(p)-1)<1e-12 and 0<=e['clean']<=1
                      and e['measured']==(1+14*e['clean'])/16,'committee forecast')
        else:
            check(b=='pooled' and d['work']['conditioned_rules']==N*32 and
                  d['work']['raw_errors']==2*N*32,'pooled work')
            for i,e in enumerate(d['events']):
                check(e['prefix']==r.sha([x[:i],y[:i],x[i]]) and
                      e['evidence']==sum(e['mode_mass']),'pooled prefix')
    return sum(t!=q for t,q in zip(clean,y,strict=True))


def compiled(model):
    kind,terms=model
    if kind not in r.KINDS[3:]:
        check(terms==[],'static terms')
    if terms is not None:
        indices=[k for triple in terms for k in triple]
        check(len(terms)<=4 and all(len(t)==3 for t in terms) and
              len(set(indices))==len(indices) and
              all(type(k) is int and 0<=k<12 for k in indices),'clause')
    return build(kind,terms or [],always=terms is None).dump().encode()


def terminal(kind,w,fire):
    state=r.BLANK
    m=iter(fire)
    for op in w[:-1]:
        if len(op)==2:
            state=r.step(kind,state,op[0]*2+op[1],False)
        else:
            state=r.step(kind,state,8+4*op[0]+op[1],next(m))
    return (state[0]>>w[-1][0])&1


def deploy(raw,model,words):
    code=compiled(model)
    check(raw==code,'program identity')
    m=r.Machine(raw)
    bits=m.run(words)
    kind,rule=model
    check(bits==[terminal(kind,w,(rule is None or r.predicate(rule,row[2])
                                  for row in w if len(row)==3)) for w in words],'interpreter')
    return bits


def fitted(rawscore,bits,goals,y,target,digest,failed):
    mistakes=sum(a^b for a,b in zip(bits,y,strict=True))
    head=r.reversal(bits,y)
    hits=sum((u^head)==t for u,t in zip(goals,target,strict=True))
    def text(a):
        return ''.join('01'[bit] for bit in a)
    score=dict(hits=(0 if failed else hits),extra=hits,head=head,err=mistakes,
               paid=text(bits),z=text(goals),hash=digest,fail=failed)
    check(r.canonical(rawscore)==r.canonical(score),'graded output')
    return score


def selected(d,cap,n,buyer):
    key=str(n)
    prefix=r.sha([d['x'][:n],d['y'][:n]])
    check(cap['prefix']==prefix and all(set(cap[q])==set(ARMS[:-1])
          for q in ('models','raw','programs')),'prefix or arms')
    work=cap['work']
    check(work['raw_errors']==2*n*N and work['cond_rules']==n*N and work['proposed']==1284 and
          work['draws']==3072 and work['practice']==1024 and work['total']==1024*3072 and
          4<=work['unique']<=1284 and 0<=work['partial']<=32*15 and
          work['program_lines']==work['total']+(work['partial']+work['unique'])*(1024+n),
          'fit work')
    check(0<=work['full_hits']<=work['hits']<=work['total'] and
          work['best_full']==cap['models']['full'],'proxy score bounds')
    check(work['profile']==min(work['minima']) and work['blind']['tried']==1028,'profile score')
    if buyer=='pooled':
        saved=d['work']['decisions'][key]
        check(cap['models']['posterior']==d['choices'][key] and saved['paid']==d['prices'][key]
              and saved['prefix']==prefix and all(saved[k]==work[k] for k in saved
                  if k not in ('paid','prefix')),'pooled choice replay')


def case(episode,locks,grades):
    g,k,buyer=[episode[a] for a in ('g','k','buyer')]
    check(set(grades['arms'])==set(ARMS) and
          all(set(a)==set(LOCK) for a in grades['arms'].values()) and
          set(locks['caps'])=={'16','32'},'coverage')
    noise=tape(episode)
    d=episode['data']
    x,y=d['x'],d['y']
    spec=v.source(g,k)
    goals=v.goals(g)
    target=[r.inspect(spec,w)[1] for w in goals]
    truth=[k,spec[1] if k in r.KINDS[3:] else []]
    graph=compiled(truth)
    seen={}
    stats=Counter(measurements=len(x),noise=noise,unique=len(set(map(r.sha,x))))
    late=Counter()
    for n in (16,32):
        cap=locks['caps'][str(n)]
        selected(d,cap,n,buyer)
        work=cap['work']
        for a in ARMS:
            if a=='oracle':
                model,raw=truth,graph
            else:
                model,raw=cap['models'][a],cap['raw'][a].encode()
                check(r.sha(raw)==cap['programs'][a],'program hash')
                if a in ('profile','full') and model[0] in r.KINDS[3:]:
                    check(model[1] is not None and len(model[1])==4,'full prior')
            if raw not in seen:
                seen[raw]=deploy(raw,model,x+goals)
            else:
                check(raw==compiled(model),'reused model')
            bits=seen[raw]
            if a=='oracle':
                check(all((value^spec[2])==t for value,t in zip(bits[32:],target,strict=True)),
                      'calibrated reference')
            for label,(lock,count) in LOCK.items():
                if lock!=n:
                    continue
                failed=over(episode['cost']) or (over(cap['cost']) and a!='oracle')
                actual=grades['arms'][a][label]
                score=fitted(actual,bits[:count],bits[32:],y[:count],target,r.sha(raw),failed)
                stats.update(deployments=1,ties=int(score['err']*2==count),failed=int(failed),
                             goals=128,refit_bits=count)
                if count==n:
                    if a in work['blind']['errors']:
                        check(score['err']==work['blind']['errors'][a],'blind fit error')
                    if a=='profile':
                        check(min(score['err'],count-score['err'])==work['profile'],'profile')
                    if a in ('posterior','full'):
                        check(score['head']==work['reverse' if a=='posterior' else 'full_reverse'],
                              'posterior orientation')
    for a,item in grades['arms'].items():
        check(item['16']['hash']==item['frozen']['hash'] and item['16']['z']==item['frozen']['z'],
              'frozen')
        if item['16']['head']!=item['frozen']['head']:
            late[a]+=1
        if item['16']['hash']!=item['cold']['hash']:
            stats['cold_changes']+=1
    stats['reloaded_graphs']=len(seen)
    return stats,late


def repair(folder,buyer,new,scores):
    old=read(folder,'fits',buyer)
    status=dict(resume=0,early_scores=0)
    previous={str((z['g'],z['k'])):r.sha(z) for z in old[:30]}
    if buyer=='pooled':
        pending=json.loads((folder/'partial.json').read_text())
        check(pending['completed']==previous and pending['next']==[old[30]['g'],old[30]['k']],
              'resume point')
        status['resume']=len(previous)
        original=json.loads(gzip.decompress((folder/'partial-scores.json.gz').read_bytes()))
        check(len(original)==4 and sorted(original,key=lambda v:v['k'])==
              sorted(scores[:4],key=lambda v:v['k']),'partial scores')
        status['early_scores']=len(original)
    changes=[]
    for then,now in zip(old,new,strict=True):
        for key in ('16','32'):
            a=then['caps'][key]
            b=now['caps'][key]
            revised=b['recheck']
            over(revised)
            joined={t:a['cost'][t]+revised[t] for t in ('cpu','wall')}
            joined['kib']=max(a['cost']['kib'],revised['kib'])
            different=[i for i in a['models'] if a['models'][i]!=b['models'][i]]
            check(set(different)<=set(('library','random')),'unrelated proposal')
            before=a['work']['blind']
            after=b['work']['blind']
            if different or before!=after:
                changes.append([then['g'],then['k'],int(key),different,before,after])
            for name in different:
                check(compiled(a['models'][name])==a['raw'][name].encode()
                      and r.sha(a['raw'][name].encode())==a['programs'][name],'prior raw')
                for item in ('models','programs','raw'):
                    a[item][name]=b[item][name]
            a['work']['blind']=after
            check(r.canonical(dict(a,recheck=revised,cost=joined))==r.canonical(b),'correction scope')
    check(r.canonical(changes)+b'\n'==(folder/f'delta-{buyer}.json').read_bytes(),'correction log')
    return dict(status,affected=len(changes),changed=sum(bool(t[3]) for t in changes))


@lru_cache(None)
def values(flat):
    fired=0
    for a,b,c in flat:
        for x in range(4096):
            if ((x>>a)&(x>>b)&~(x>>c))&1:
                fired|=1<<x
    return fired


def summarize(stages,prices,rows):
    tapes,fit,scores=stages
    by_arm={}
    for law,arms in rows.items():
        by_arm[law]={}
        for arm,series in arms.items():
            solved=[[x>=116 for x in t] for t in series]
            first=[16 if t[0] else 32 if t[1] else 33 for t in solved]
            by_arm[law][arm]=dict(hits=series,first=first,capped=256-16*first.count(16),
                                solved=list(map(sum,zip(*solved))),sums=list(map(sum,zip(*series))))
    caps=[row['caps'][n] for row in fit for n in ('16','32')]
    def costs(group):
        cpu=[v['cost']['cpu'] for v in group]
        return dict(cpu=sum(cpu),wall=sum(v['cost']['wall'] for v in group),
                    peak=max(v['cost']['kib'] for v in group),slowest=max(cpu))
    resources=dict(acquire=costs(tapes),induce=costs(caps),deploy=costs(scores),prices=prices,
                   encoded=sum(len(raw.encode()) for c in caps for raw in c['raw'].values()),
                   proposals={k:sum(c['work'][k] for c in caps)
                              for k in ('program_lines','cond_rules','partial','proposed','unique')})
    terms=[]
    def clauses(items):
        return tuple(tuple(sorted(t[:2]))+(t[2],) for t in items)
    for row in fit:
        group,law=row['g'],row['k']
        if law in r.KINDS[3:]:
            true=clauses(v.source(group,law)[1])
            for n in ('16','32'):
                for arm in ('posterior','profile','full'):
                    kind,q=row['caps'][n]['models'][arm]
                    learned=clauses(q)
                    count=(values(true)^values(learned)).bit_count()
                    terms.append([group,law,int(n),arm,kind,len(q),len(set(true)&set(learned)),count])
    return dict(costs=resources,report=by_arm,rules=terms)


def overview(record):
    from math import log, sqrt, ceil
    m=len(BUYERS)*len(ARMS)
    # Within deadline: 24 choices at 16. At 32 each is available frozen or reopened.
    pairs=len(r.KINDS)*sum(i*(i-1)//2 for i in (m,2*m))
    radius=sqrt(log(40*pairs)/4)
    minimum=ceil(2*log(40*pairs)*64**2)
    check({k:v for k,v in record.items() if k!='data'}==dict(arms=m,contrasts=pairs,
           radius=radius,groups_for_half_margin=minimum) and set(record['data'])==set(BUYERS),
           'summary coverage')


def run(folder,buyers=BUYERS):
    output={}
    record=json.loads((folder/'screen.json').read_bytes())
    overview(record)
    for buyer in buyers:
        stages=[read(folder,s,buyer) for s in ('tapes','repaired','scores')]
        totals=Counter()
        prices={key:Counter() for key in ('16','32')}
        late=Counter()
        costs={s:[] for s in ('buy','16','32','grade')}
        rows={}
        for e,c,s in zip(*stages,strict=True):
            stats,new=case(e,c,s)
            totals.update(stats)
            late.update(new)
            costs['buy'].append(e['cost'])
            costs['grade'].append(s['cost'])
            for n,p in e['data']['prices'].items():
                prices[n].update(p)
                costs[n].append(c['caps'][n]['cost'])
            for a,deadline in s['arms'].items():
                bank=rows.setdefault(e['k'],{}).setdefault(a,[])
                bank.append([deadline[m]['hits'] for m in LOCK])
        scores={law:{a:[list(map(sum,zip(*data))),[sum(x>=116 for x in seq) for seq in zip(*data)]]
                     for a,data in models.items()} for law,models in rows.items()}
        expense={s:dict(cpu=round(sum(z['cpu'] for z in c),6),peak_kib=max(z['kib'] for z in c),
                   excess=sum(over(z) for z in c)) for s,c in costs.items()}
        correction=repair(folder,buyer,stages[1],stages[2])
        check(r.canonical(record['data'][buyer])==r.canonical(summarize(stages,prices,rows)),'summary')
        output[buyer]=dict(stats=totals,late_changes=late,scores=scores,prices=prices,costs=expense,
                           repair=correction,
                           hit_vectors=r.sha(rows),source=[r.sha(a) for a in stages])
    return output


if __name__=='__main__':
    path=Path(sys.argv[1]) if len(sys.argv)>1 else Path('aliases')
    print(r.canonical(run(path,sys.argv[2:] or BUYERS)).decode())
