"""Source-specific independent scoring and logical checks, development only.
No model imports. Verify the public transaction streams with actual SQLite
and a distinct last-access rule. Recompute collisions, heads and losses."""
import json,hashlib,math
from itertools import combinations
from collections import Counter
from pathlib import Path
from .device import KINDS,setup,trial,goals

def h(x):
    return hashlib.sha256(json.dumps(x,separators=(',',':'),sort_keys=True).encode()).hexdigest()

def expected(w,layout,alias):
    # Last access distance measured on distinct intervening keys.
    bank=layout[w[-1]//64]
    key=w[-1]%64 if alias else w[-1]
    others=set()
    for x in reversed(w[:-1]):
        if layout[x//64]!=bank:continue
        u=x%64 if alias else x
        if u==key:return int(len(others)<3)
        others.add(u)
    return 0

def partitions(k=8):
    if k==1:
        yield (0,)
    else:
        for p in partitions(k-1):
            for g in range(max(p)+2):
                yield p+(g,)

def require(x):
    if not x:raise ValueError('invalid evidence')

def check_row(r,keys):
    params=setup(r['seed'],r['kind'])
    qs=goals(r['seed'])
    require(h(qs)==r['qs'] and len(qs)==128)
    truth=sum(trial(w,*params)<<i for i,w in enumerate(qs))
    require(truth==r['truth'])
    paid=[];history=[];cost=0;seen=set()
    for i,log in enumerate(r['logs']):
        c={k:v for k,v in log.items() if k not in ('y','commit')}
        require(h([c,history])==log['commit'])
        w=tuple(c['word'])
        require(c['records']==i and c['remaining']==32-i and 1<=len(w)<=10)
        require(w not in seen and all(x%64<8 for x in w) and log['i'] not in {j for j,y in history})
        seen.add(w)
        y=trial(w,*params)
        require(log['y']==y==expected(w,*params[:2])^params[2])
        if i:
            require(c['forecast']==expected(w,*keys[c['program']])^params[2])
        paid.append((w,y))
        history.append((log['i'],y))
        cost+=1+len(w)
        if (i+1)%8==0:require(cost==r['states'][str(i+1)]['cost'])
    require(len(paid)==32 and cost<=352)
    position=r['states']['16']['index']
    before=keys[-1]
    require(before==(tuple(range(8)),0))
    def conflict(p):
        seen={}
        for i,(w,y) in enumerate(paid,1):
            bit=expected(w,*p)
            if bit in seen and seen[bit][1]!=y:return [seen[bit][0],i]
            seen[bit]=(i,y)
    require(conflict(before)==r['old_collision'] and conflict(keys[position])==r['new_collision'])
    for n in (16,32):
        o=r['out'][str(n)]
        for a,idx in [('live',position),('known',o['index']),('pooled',r['states'][str(n)]['index']),
                      ('oracle',r['target']),('fixed',len(keys)-1),('late',r['states'][str(n)]['index']),
                      ('frozen24',r['states'][str(min(24,n))]['index'])]:
            p=keys[idx]
            freq=Counter((expected(w,*p),y) for w,y in paid[:n])
            head=[int(freq[b,1]>freq[b,0]) for b in (0,1)]
            mask=sum(head[expected(w,*p)]<<i for i,w in enumerate(qs))
            require(o['deploy'][a][1:]==[head,mask])
        for a,(_,head,mask) in o['deploy'].items():
            require(o['correct'][a]==128-(mask^truth).bit_count())
        require(o['correct']['oracle']==128)
    require(r['out']['16']['deploy']['live'][0]==r['out']['32']['deploy']['live'][0])

def limits():
    # Probability of an unlabeled partition under setup(). Randomly
    # ordered first k ports seed the groups. There are k! * product(s)
    # favorable ordered choices, then one specified assignment per port.
    probs=[]
    for p in partitions():
        k=max(p)+1
        if 2<=k<=5:
            probs.append(math.prod(Counter(p).values())*math.factorial(k)/math.perm(8,k)/k**(8-k)/4)
    require(abs(sum(probs)-1)<1e-10)
    return dict(support=len(probs),max_exact_map_probability_with_8_bits=sum(sorted(probs,reverse=True)[:256]))

def grade(rows):
    keys=[(p,a) for p in partitions() for a in range(1+int(max(p)<7))]
    require(len(rows)==48 and [(r['seed'],r['kind']) for r in rows]==[(i,k) for i in range(101,113) for k in KINDS])
    for r in rows:check_row(r,keys)
    for i in range(0,48,4):
        require(rows[i]['logs'][:8]==rows[i+1]['logs'][:8]==rows[i+2]['logs'][:8])
    by={}
    for k in KINDS:
        cases=[r for r in rows if r['kind']==k]
        grp=dict(old_conflicts=sum(bool(r['old_collision']) for r in cases),
                 frozen_conflicts=sum(bool(r['new_collision']) for r in cases))
        for n in ('16','32'):
            grp[n]=dict(correct=dict(sum((Counter(r['out'][n]['correct']) for r in cases),Counter())),
                        total=128*len(cases),unique=sum(r['states'][n]['remaining']==1 for r in cases),
                        min_resets_plus_events=min(r['states'][n]['cost'] for r in cases),
                        max_resets_plus_events=max(r['states'][n]['cost'] for r in cases))
        by[k]=grp
    return dict(theory=limits(),by=by,tests=len(rows)*32,goals=len(rows)*128,
                fresh_children=2*len(rows),changed_last8=sum(r['states']['24']['index']!=r['states']['32']['index'] for r in rows))
if __name__=='__main__':
    import sys
    with open(sys.argv[1]) as f:
        prior=json.loads(next(f))
        print(json.dumps(grade([json.loads(s) for s in f]),indent=1))
