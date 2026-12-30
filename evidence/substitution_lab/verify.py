"""Post-lock verifier. Derive the abstract graphs from paid tests, regrade all fits,
and examine unbounded agreement against separately written reference machines."""
from .host import KINDS,goals,service,prior,maps,samples,read
from .expert import ALPH
from .diagnostic_test import donors
from collections import deque,Counter
from itertools import product
from lab.merge_transducer import compile_table
from hashlib import sha256
from pathlib import Path
from random import Random
import json,sys

def check(ok):
    if not ok:raise ValueError('verification failure')

def reference(kind,k,s):
    state,v=k
    for a in s:
        if kind=='csv':
            if state=='escape':state='word'
            elif state=='literal':state='quoted'
            elif state=='quoted':
                if a=='"':state='after'
                if a==chr(92):state='literal'
            elif a==',':
                v=1-v
                state='start'
            elif a=='"' and state in ('start','after'):state='quoted'
            elif a==chr(92) and state!='after':state='escape'
            else:state='word'
        elif kind=='shell':
            if state=='space':
                if a==',':continue
                v=1-v
                state='word'
            if state=='word':
                state={',':'space',chr(92):'escape','"':'double',"'":'single'}.get(a,'word')
            elif state=='single':
                if a=="'":state='word'
            elif state=='double':
                if a=='"':state='word'
                if a==chr(92):state='literal'
            elif state=='literal':state='double'
            elif state=='escape':state='word'
    return (state,v),int(v if kind=='csv' or state in ('word','space') else 0)

def product_test(kind,keys,g,head):
    start=('word',1)
    seen={(start,0)}
    q=deque([(start,0,[])])
    while q:
        state,i,w=q.popleft()
        for x,token in enumerate(keys):
            next_state,y=reference(kind,state,token)
            z,j=g[i][x]
            if head[z]!=y:return dict(exact=False,witness=w+[x])
            if (next_state,j) not in seen:
                seen.add((next_state,j));q.append((next_state,j,w+[x]))
    return dict(exact=True,pairs=len(seen))

def audit_donor(m,i):
    kind=KINDS[i]
    keys=Random(f'token/{i}').sample(list(ALPH),5)
    obs={}
    for w,y in m['log']:
        check(len(y)==len(w)+1)
        p='x'
        for j,b in enumerate(y):
            if j:p+=keys[w[j-1]]
            check(b==read(kind,p))
            check(obs.setdefault(tuple(w[:j]),b)==b)
    def state(p):
        return tuple(obs[tuple(p+q)] for q in m['tests'])
    ids={state(p):j for j,p in enumerate(m['reps'])}
    check(len(ids)==len(m['reps']))
    edges=[[ids[state(p+[a])] for a in range(5)] for p in m['reps']]
    labels=[obs[tuple(p)] for p in m['reps']]
    check(edges==m['H'] and labels==m['Y'])
    for s in m['splits']:
        a,b=s['left'],s['right']
        j=len(s['before'])
        check(state(a)[:j]==state(b)[:j] and state(a)[j]!=state(b)[j])
    g=[[(labels[j],j) for j in row] for row in edges]
    return product_test(kind,keys,g,[0,1])

def simulate(g,w):
    i=0
    for x in w:
        u,i=g[i][x]
        yield u

def key(x):
    return sha256(json.dumps(x,separators=(',',':')).encode()).hexdigest()

def verify(r):
    seed,k=r['seed'],r['kind']
    f=service(seed,k)
    tape=samples(seed)
    data=r['paid']
    check(len(data)==len({tuple(w) for w,y in data})==32)
    check(all(tuple(y)==f(w) for w,y in data))
    check(all(list(w)==data[i][0] for i,w in enumerate(tape) if i<12 or i>=16))
    for name in ('story','passive'):
        pending=data[:12]
        for event in r[name]['events']:
            body={a:b for a,b in event.items() if a not in ('commit','after','y')}
            check(key(pending)==event['before'] and key(body)==event['commit'])
            pair=[event['word'],event['y']]
            check(list(f(pair[0]))==pair[1])
            if name=='story':check(pair==data[len(pending)])
            else:check(tuple(pair[0])==tape[len(pending)])
            if event['reason']=='split':
                weights=[v for _,v in event['forecasts']]
                check(len(weights)>1 and sum(weights)==event['mass'])
                check(sum(weights)**2-sum(z*z for z in weights)==event['value'])
            pending=pending+[pair]
    W=goals(seed)
    Y=[f(w) for w in W]
    keys=maps(seed)[1]
    if k in KINDS[:2]:
        for w,y in zip(W,Y):
            state=('word',1)
            for i,v in zip(w,y):
                state,u=reference(k,state,keys[i]);check(u==v)
    checks={}
    for n in ('16','32'):
        checks[n]={}
        for name,G in r['banks'][n].items():
            d=data if name!='random' else [(w,f(w)) for w in tape]
            C=[[0,0],[0,0]]
            for w,y in d[:int(n)]:
                for a,b in zip(simulate(G,w),y,strict=True):C[a][b]+=1
            head=[int(b>a) for a,b in C]
            pred=[tuple(head[t] for t in simulate(G,w)) for w in W]
            stat=dict(counts=C,head=head,sha=sha256(compile_table(G).encode()).hexdigest(),
                      whole=sum(a==b for a,b in zip(pred,Y)),final=sum(a[-1]==b[-1] for a,b in zip(pred,Y)),
                      bits_right=sum(i==j for a,b in zip(pred,Y) for i,j in zip(a,b)))
            check(stat==r['grades'][n][name])
            if k in KINDS[:2]:
                test=product_test(k,keys,G,head)
                if not test['exact']:
                    w=test['witness']
                    check(tuple(head[t] for t in simulate(G,w))!=f(w))
                checks[n][name]=test
        g=r['banks'][n]
        check(g['held']==g['restore']==r['banks']['16']['held'])
        check(g['cold']==g['revised'])
        check(g['cut_lock']==r['banks']['16']['cut'])
    return checks

def report(rows):
    check([(r['seed'],r['kind']) for r in rows]==[(j,k) for j in range(210,218) for k in KINDS])
    for j in range(0,len(rows),4):check(rows[j]['paid'][:8]==rows[j+1]['paid'][:8])
    sources=[audit_donor(m,i) for i,m in enumerate(donors())]
    evidence={str(r['seed'])+r['kind']:verify(r) for r in rows}
    stats={}
    for k in KINDS:
        group=[r for r in rows if r['kind']==k]
        out=stats[k]=dict(choices=Counter(e['reason'] for r in group for e in r['story']['events']),
                          search_ns=sum(r['search_ns'] for r in group),
                          total_ns=sum(r['total_ns'] for r in group))
        for n in ('16','32'):
            scores=out[n]={}
            for a in group[0]['grades'][n]:
                z=scores[a]={m:sum(r['grades'][n][a][m] for r in group) for m in ('whole','bits_right','final')}
                if k in KINDS[:2]:z['exact']=sum(evidence[str(r['seed'])+k][n][a]['exact'] for r in group)
    return dict(donors=sources,results=stats,proof=evidence,
                peak_kb=max(r['peak_kb'] for r in rows),
                fits=sum(len(x) for r in rows for x in r['grades'].values()))
if __name__=='__main__':
    with open(sys.argv[1]) as f:
        start=next(f)
        print(json.dumps(report(list(map(json.loads,f))),separators=(',',':')))
