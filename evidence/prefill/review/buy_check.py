"""Independent purchase and compatible-bank checks for the three prefill buyers."""
from collections import Counter
from math import isclose
from random import Random
import numpy as np

if __package__:
    from . import fields as f
else:
    import fields as f

ORD = [j for j in range(21) if j%7!=5]
MEANS = [5,12,19]


def commission(y):
    f.check(y[0] in (1,5), 'orientation')
    flag = y[0]==5
    op = [f.arithmetic(k,1,5) for k in range(7)].index(6-y[1] if flag else y[1])
    return flag, ['flat',op,[],[]]


def probe(j,keys,values=None):
    if values is None:
        values = [2,4,6] if j in MEANS else [1,2,4]
    return [0]+[7*(1+i)+values[k] for k,i in enumerate(keys)]+[f.diagnostic(j),154+j]


def fixed():
    seq = f.START+[probe(j,[0,1,2]) for j in ORD+MEANS]
    for i,j in enumerate(ORD[:9]):
        origin = 3+i%6
        stride = 6+(i>=6)
        seq.append(probe(j,[origin+stride*d for d in range(3)], [1,2,4] if i<6 else [4,1,2]))
    return seq


def menu(n):
    r = Random(16696350+n)
    words = []
    for _ in range(1 if n==2 else 16):
        readers = list(range(21))
        r.shuffle(readers)
        for j in readers:
            words.append(probe(j,r.sample(range(21),3)))
    return words[:6] if n==2 else words


def multiplicities(groups, domain, picks):
    """DP by occupied anonymous slots, one independent sum per membership pattern."""
    unseen = 7-len(groups)
    outcome = []
    for mask in range(1<<len(picks)):
        dp = [1]+[0]*unseen
        for j,allowed in domain.items():
            if j in picks and (mask>>picks.index(j))&1:
                continue
            n = len(allowed)-(j in picks)
            # Existing explicit groups are occupied by anchors already.
            names = int(j>=3)
            step = [0]*(unseen+1)
            for k,ways in enumerate(dp):
                step[k] += ways*(n+names*k)
                if names and k<unseen:
                    step[k+1] += ways*(unseen-k)
            dp = step
        outcome.append(dp[-1])
    return outcome


def exposure(k):
    return sum((21**10 - 21**(10-h)*(21-k)**h) for h in (5,7,9,10))


def bids(groups, fixed_keys, domain, is_total):
    options = []
    for key,readers in sorted(groups.items()):
        j = min(readers,key=lambda v:(v%7==5,v))
        widths = [(len(avail)+(7-len(groups))*(i>=3),i)
                  for i,avail in domain.items() if key in avail]
        chosen = [i for width,i in sorted(widths)[:2 if (is_total and j in MEANS) else 3]]
        if not chosen:
            continue
        masses = multiplicities(groups,domain,chosen)
        k = list(fixed_keys.values()).count(key)
        gain = sum(m*(exposure(k+min(mask.bit_count(),1+is_total))-exposure(k))
                   for mask,m in enumerate(masses))
        options.append([key,j,chosen,gain*sum(6-(i in MEANS) for i in readers),masses])
    return options


def cluster(y):
    """Rebuild the chronological controller. Only the reply at the just-issued index is read."""
    words,notes = [],[]
    def request(w,stage,**kwargs):
        words.append(w)
        notes.append(dict(stage=stage,**kwargs))
        z = y[len(words)-1]
        if y[0]==5:
            z = 6-z
        if w[-1]>=154 and (w[-1]-154)%7 in (3,6):
            z = 6-z
        return z

    def pad(stage):
        for w in fixed()[len(words):]:
            request(w,stage)
        return words,notes

    f.check(request([1],'literal')==1,'literal')
    if request([1,12],'isolated')!=1:
        return pad('shift')
    groups,observed = {},{}
    for j in ORD:
        val = request(probe(j,[0,1,2]),'cluster')
        if val:
            label = max(i for i in range(3) if val & (1<<i))
            f.check(observed.setdefault(label,val)==val,'inconsistent group')
            groups.setdefault(label,[]).append(j)
        if sum(map(len,groups.values()))==9:
            break
    law = True if set(observed.values()) & {3,5,6} else None
    if not groups:
        val = request(probe(5,[2,2],[2,2]),'mean-or-empty')
        if val==0:
            return pad('empty')
        groups[2] = MEANS[:]
        law = val==2
    elif any(len(v)<3 for v in groups.values()):
        for i,j in enumerate(MEANS):
            partial = sorted(k for k,v in groups.items() if len(v)<3)
            if not partial:
                break
            if len(partial)==1 and len(groups[partial[0]])==i:
                groups[partial[0]].extend(MEANS[i:])
                break
            val = request(probe(j,partial),'fill',labels=partial)
            if val:
                groups[partial[val-1]].append(j)
    elif 2 not in groups:
        groups[2] = MEANS[:]
    elif len(groups)<3:
        absent = [k for k in (0,1) if k not in groups]
        val = request(probe(5,absent),'absent',labels=absent)
        if val:
            groups[absent[int(val>=2)]] = MEANS[:]
            if val==3:
                law = True
    f.check(all(len(r)==3 for r in groups.values()),'reader capacities')
    known,domain = {},{}
    for i in range(21):
        if i in groups:
            known[i] = i
        else:
            opts = {j for j in groups if i>=3 or j>i}
            if i<3 and len(opts)==1:
                known[i] = min(opts)
            else:
                domain[i] = opts

    def restrict(i,label,hit):
        if hit:
            known[i] = label
            del domain[i]
        else:
            domain[i].remove(label)
            if i<3 and len(domain[i])==1:
                known[i] = min(domain.pop(i))

    if law is None:
        extra = 0 if 0 in domain else 3
        label = min(domain[extra],key=lambda k:(sum(i in MEANS for i in groups[k]),k))
        reader = min(i for i in groups[label] if i in ORD)
        val = request(probe(reader,[label,label,extra],[1,1,4]),'mode',target=label,extra=extra)
        law,hit = {1:(False,False),2:(True,False),4:(False,True),6:(True,True)}[val]
        restrict(extra,label,hit)
    if law and 0 in domain:
        g = min(observed)
        restrict(0,g,observed[g]%2==1)
    while len(words)<32:
        options = bids(groups,known,domain,law)
        if not options:
            return pad('covered')
        k,j,keys,_,_ = min(options,key=lambda b:(-b[3],b[0]))
        w = probe(j,keys)
        val = request(w,'extend',total=law,target=k,proposals=options)
        # Recover forced memberships by enumerating bit patterns, including saturation.
        compatible = []
        for mask in range(1<<len(keys)):
            values = [t%7 for i,t in enumerate(w[1:-2]) if mask>>i&1]
            raw = min(6,sum(values)) if law else (values or [0])[-1]
            if (raw//2 if j in MEANS else raw)==val:
                compatible.append(mask)
        f.check(compatible,'unreachable extension')
        for idx,writer in enumerate(keys):
            bits = {(m>>idx)&1 for m in compatible}
            if len(bits)==1:
                restrict(writer,k,bool(min(bits)))
    return words,notes


def forecast(models,flags,words):
    """Observe the final reader only. Compute last hits by mask order and sums by dot."""
    f.check(len(models)==len(flags)>0,'forecast bank')
    for w in words:
        f.legal(w,6)
        f.check(4<=len(w)<=6 and w[-1]>=154 and w[-2]==f.diagnostic(w[-1]-154)
                and all(7<=z<154 for z in w[1:-2]),'diagnostic format')
    j = np.array([w[-1]-154 for w in words])
    keys = np.full((len(words),3),-1)
    arg = np.zeros_like(keys)
    for i,w in enumerate(words):
        for h,t in enumerate(w[1:-2]):
            keys[i,h],arg[i,h] = divmod(t-7,7)
    a = np.array([m[2] or [-1]*21 for m in models])
    b = np.array([m[3] or [-2]*21 for m in models])
    hits = (a[:,keys]==b[:,j,None]) & (keys>=0)
    summed = np.minimum(6,(arg*hits).sum(2))
    positions = np.max(hits*np.arange(1,4), axis=2)
    last = np.vstack((np.zeros(len(j),dtype=int),arg.T))[positions,np.arange(len(j))]
    total = np.asarray([m[0]=='total' for m in models])
    value = np.where(total[:,None],summed,last)
    table = np.array([[[f.arithmetic((r+s)%7,f.diagnostic(r),v) for v in range(7)]
                       for r in range(7)] for s in range(7)])
    shifts = np.array([m[1] for m in models])[:,None]
    z = table[shifts,j%7,value]
    return np.where(np.array(flags)[:,None],6-z,z)


def bank(stats,x,y,scale,winner=None):
    rows,wt = stats['survivors'],stats['weights']
    flag,initial = commission(y)
    direct = f.orient(f.final(f.simulate(initial,x)),y)[1]
    flat = min(direct)==0
    f.check(stats['scale']==scale and stats['flat_dominates']==flat and
            len(rows)==len(wt)>0 and all(w>0 for w in wt) and isclose(sum(wt),1.),'bank weights')
    probs = {'flat':(1/6 if initial[1] else 2) if flat else 0.}
    for k in ('last','total'):
        s = stats['strata'][k]
        failure = sum(s[j] for j in ('read_failures','empty_domain','box_failures','unused_slot'))
        f.check(s['attempts']==32768*scale*s['possible']==s['accepted']+failure
                and s['write_assignments']==21*(s['accepted']+s['unused_slot']), 'sampler counters')
        f.check((s['likelihood']>0)==(s['accepted']>0) and
                0<=s['ess']<=s['accepted']+1e-6 and 0<=s['peak_share']<=1, 'mode estimates')
        probs[k] = s['likelihood']
    f.check(stats['mode_mass']==probs and stats['complete']==(not any(
            d['possible'] for d in stats['strata'].values())), 'bank strata')
    denom = sum(probs.values())
    f.check(stats['fallback']==(denom==0), 'fallback')
    for row in rows:
        f.layout(row)
        f.check(row[1]==initial[1], 'bank shifted')
    if denom:
        multiplicity = Counter()
        for row,p in zip(rows,wt):
            kind = row[0]
            f.check(probs[kind]>0,'zero mass')
            count = p*denom*(1 if kind=='flat' else 128)/probs[kind]
            f.check(round(count)>=1 and abs(round(count)-count)<1e-7,'resampled mass')
            multiplicity[kind] += round(count)
        f.check(multiplicity=={k:(1 if k=='flat' else 128) for k,v in probs.items() if v},
                'resampling count')
        f.check(stats['flags']==[flag]*len(rows) and stats['costs']==[0]*len(rows)
                and np.all(forecast(rows,stats['flags'],x[2:])==y[2:]), 'contradictory bank')
    else:
        f.check(rows==[initial] and stats['costs']==[min(direct)]
                and stats['flags']==[direct[1]<direct[0]], 'fallback cost')
    model = rows[0] if winner is None else winner
    rev,errors = f.orient(f.final(f.simulate(model,x)),y)
    f.check([rev,errors,min(errors)]==[stats[t] for t in ('flag','errors','cost')]
            and (not denom or errors[int(flag)]==0), 'selected cost')
    if not denom or flat:
        f.check(model==initial, 'control')
    if winner is None or not denom or flat:
        f.check(not any(stats['decision'].values()) and stats['estimated_quality'] is None,
                'absent optimization')
    else:
        f.check(stats['decision']['resamples']==min(scale*1024,2048)
                and 0<=stats['initial_quality']<=stats['estimated_quality']<=1+1e-9,
                'decision accounting')
    return Counter(banks=1,rows=len(rows),checked_rows=len(rows)*len(x),
                   attempts=sum(d['attempts'] for d in stats['strata'].values()),
                   fallback=int(not denom),complete=int(stats['complete']))


def entropy(pred,wt,words,limit,audit=None):
    p = np.array(wt)
    offered = np.arange(len(words))
    used,picks,history = set(),[],[]
    for _ in range(limit):
        if not picks:
            partition = np.zeros(len(p),dtype=int)
        else:
            _,partition = np.unique(pred[:,picks],axis=0,return_inverse=True)
        bucket = partition.reshape(-1,1)*7+pred
        joint = np.zeros((1+int(bucket.max()),len(words)))
        np.add.at(joint,(bucket,offered),p[:,None])
        values = np.asfortranarray(joint[bucket,offered].T)
        H = -np.sum(p*np.log(np.clip(values,1e-300,None)),axis=1)
        H[[tuple(w) in used for w in words]] = -1.
        best = max(range(len(H)),key=H.__getitem__)
        f.check(H[best]>-1,'empty greedy set')
        if audit is not None:
            near = np.flatnonzero(H>=H[best]-1e-12)
            audit.update(exact_top_ties=int((H==H[best]).sum()>1), within_1e_minus_12=int(len(near)>1),
                         earliest_near_differs=int(near[0]!=best))
        picks.append(best)
        used.add(tuple(words[best]))
        history.append(dict(entropy=float(H[best]), scores=f.sha(H.astype('<f8').tobytes())))
    return picks,history


def verify(buyer,tape,truth,sign):
    x,y,d = (tape[key] for key in ('x','y','decisions'))
    f.check(len(x)==len(y)==32 and y==f.final(f.simulate(truth,x),sign), 'purchase replies')
    c = f.billing(x)
    bill = dict(tokens=c['tokens'],ratings=c['ratings'],buttons=c['key_choices'],
                defaults=c['defaults'],breaks=c['line_breaks'],resets=c['resets'],replies=c['replies'])
    f.check(tape['events']==f.tape(x,y)['keys'] and bill==tape['bill'],'events or billing')
    work = Counter()
    if buyer=='fixed':
        f.check(not d and fixed()==x,'fixed')
    elif buyer=='cluster':
        xx,dd = cluster(y)
        f.check(xx==x and f.wire(dd)==f.wire(d), 'cluster')
        work.update(row['stage'] for row in dd)
    else:
        f.check(buyer=='information' and x[:8]==f.START+menu(2) and len(d)==4,'information')
        for n,rec in zip((8,12,16,24),d):
            stat,grid = rec['sample'],menu(n)
            work.update(bank(stat,x[:n],y[:n],1))
            z = forecast(stat['survivors'],stat['flags'],grid)
            picks,h = entropy(z,stat['weights'],grid,4 if n<=12 else 8,work)
            work.update(forecasts=z.size,steps=len(picks),scored_offers=len(picks)*len(grid))
            want = dict(n=n, prefix=f.sha([x[:n],y[:n]]), sample=stat, proposals=f.sha(grid),
                        forecast=f.sha(z.astype('i1').tobytes()), choices=picks,details=h)
            f.check(f.wire(want)==f.wire(rec) and x[n:n+len(picks)]==[grid[i] for i in picks],
                    'information ranking')
    return work
