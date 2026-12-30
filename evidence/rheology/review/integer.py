"""Independent development audit of the integer pilot rival."""
from functools import lru_cache
from hashlib import sha256
import base64
import json
import lzma
import math
from pathlib import Path
import numpy as np

if __package__:
    from . import reader as r
else:
    import reader as r

f = r.f
SCALE = np.array(f.SCALE[:568])


if __package__:
    from ..binary import scale_test, blocks, count, enumerate_profiles
else:
    from binary import scale_test, blocks, count, enumerate_profiles


def archive():
    return lzma.decompress(base64.b64decode(Path('rheology/challenge.xz.b64').read_bytes()))


def dataset():
    pilot = list(map(json.loads,r.decode().splitlines()))
    raw = archive()
    rows = list(map(json.loads,raw.splitlines()))
    return pilot,rows,sha256(raw).hexdigest()


@lru_cache(None)
def quadrature():
    radicands = [2,3,5,7,11,13,17,19,23,29,31,37,41,43]
    q = np.arange(1,193)[:,None]*np.sqrt(radicands)
    codes = np.floor((q-np.floor(q))*75).astype(int)
    actions = np.stack([codes%25,1+codes//25],axis=2)
    return np.ascontiguousarray(np.vstack((f.design(actions[:96,:10]),f.design(actions[96:])))[:,:568])


def positive(x,y,ridge,iterations=48):
    w = np.zeros(x.shape[1])
    chosen = []
    for _ in range(iterations):
        direction = x.T@(y-x@w)-ridge*w
        direction[chosen] = 0
        k = int(direction.argmax())
        if direction[k]<1e-10:
            break
        chosen.append(k)
        while chosen:
            active = x[:,chosen]
            optimum = np.linalg.solve(active.T@active+ridge*np.eye(len(chosen)),active.T@y)
            neg = optimum<=0
            if not neg.any():
                w[chosen] = optimum
                break
            base = w[chosen]
            step = (base[neg]/np.maximum(1e-15,base[neg]-optimum[neg])).min()
            w[chosen] = base+step*(optimum-base)
            w[w<1e-12] = 0
            chosen = [j for j in chosen if w[j]>0]
    return w


def beam(data,y,prior,scales):
    # Replay the numerical beam, then check terminal witnesses by rounded
    # readings rather than the searcher's interval inequalities.
    unique,groups = blocks(data)
    first = np.array([g[0] for g in groups])
    g = len(first)
    sizes = np.array(list(map(len,groups)))
    top = SCALE[468:]
    residual = data-y[:,None]*top/1000
    var,basis = np.linalg.eigh(residual@residual.T/100)
    matrix = (basis/np.sqrt(var+.001)).T@residual[:,first]
    center = matrix@sizes/100
    probs = np.array([prior[cols].sum() for cols in groups])
    candidate,weight = np.divmod(np.arange(8*g),8)
    weight += 1
    change = matrix[:,candidate].T*weight[:,None]
    previous,prev_gain = np.array([-1]),np.array([8])
    fitted = np.zeros((1,len(y)))
    counts = np.zeros((1,g),int)
    used = counts.copy()
    budget = 0
    for left in reversed(range(8)):
        budget += len(counts)*len(change)
        shift = change+(left*.5*(weight[:,None]+1))*center
        value = np.sum(fitted**2,axis=1)[:,None]+np.sum(shift**2,axis=1)[None,:]+2*fitted@shift.T
        value /= 1+left*(weight+1)*(2*weight+1)/6
        value -= .4*np.log(probs[candidate]+.02)
        possible = (weight<prev_gain[:,None])|((weight==prev_gain[:,None])&(candidate>=previous[:,None]))
        possible &= used[:,candidate]<sizes[candidate]
        denominator = (counts@top[first])[:,None]+weight*top[first[candidate]]
        lower = np.searchsorted(scales,denominator+14*left)
        upper = np.searchsorted(scales,denominator+23*left*weight,side='right')
        possible &= lower<upper
        legal = np.flatnonzero(possible)
        if not len(legal):
            return budget,0
        best = legal[np.argsort(value.ravel()[legal],kind='stable')[:24]]
        parent,idx = np.divmod(best,len(weight))
        previous,prev_gain = candidate[idx],weight[idx]
        counts = counts[parent]
        used = used[parent]
        counts[np.arange(len(idx)),previous] += prev_gain
        used[np.arange(len(idx)),previous] += 1
        fitted = fitted[parent]+change[idx]
    estimates = np.rint(1000*(counts@unique.T)/(counts@top[first])[:,None])
    return budget,int((estimates==y).all(1).sum())


def compressed(raw,y,slide,stats):
    section = slice(468,568) if slide else slice(0,468)
    public = quadrature()[:,section]
    x = raw[:,section]/SCALE[section]
    mean = positive(x,y/1000.,.0003 if slide else .0001)
    if slide:
        mean /= max(mean.sum(),1e-12)
        scales = list(scale_test(y,112,1472))
        f.check(len(scales)==stats['slide_scales'],'slide denominator')
        f.check(len(blocks(raw[:,section])[1])==stats['slide_signatures'],'slide groups')
        cost,hits = beam(raw[:,section],y,mean,scales)
        f.check(cost==stats['beam'] and hits==stats['slide_hits']==0,'beam work or hits')
    merged = np.vstack((24*x,public))
    goal = np.r_[24*(y/1000.),public@mean]
    out = positive(merged,goal,1e-5,16)
    if not out.any():
        out[mean.argmax()] = 1
    out /= out.sum()
    return [[section.start+int(i),float(out[i])] for i in np.flatnonzero(out)]


def center(groups,answers):
    public = quadrature()
    averaged = np.column_stack([public[:,cols].mean(1) for cols in groups])
    fractions = np.zeros((len(answers),len(groups)))
    weights = []
    for row,(den,selected,count_) in zip(fractions,answers):
        weights.append(count_)
        for k,q in selected:
            row[k] = q/den
    mean = averaged@np.average(fractions,axis=0,weights=np.array(weights,float))
    predicted = fractions@averaged.T
    choice = ((predicted-mean)**2).mean(1).argmin()
    profile = fractions[choice]
    return representatives(groups,profile)


def representatives(groups,profile):
    chosen = []
    for g in np.flatnonzero(profile):
        cols = groups[g]
        states = quadrature()[:,cols]
        k = ((states-states.mean(1)[:,None])**2).sum(0).argmin()
        chosen.append([cols[k],float(profile[g])])
    return chosen


def check_grouped(data,y,spec,stats,groups):
    # Validate compressed output against a physical eight-component profile,
    # even when the published list of all visited branches is unavailable.
    positions = {j:g for g,cols in enumerate(groups) for j in cols}
    profile = np.zeros(len(groups))
    for j,w in spec:
        f.check(j in positions and 0<w<=1,'representative index')
        profile[positions[j]] += w
    f.check(spec==representatives(groups,profile),'representative')
    template = data[:,[cols[0] for cols in groups]]
    for denominator,targets in scale_test(y,8,64).items():
        mass = np.rint(denominator*profile).astype(int)
        if not np.array_equal(mass/denominator,profile):
            continue
        if (template@mass).tolist()!=targets:
            continue
        multiplicity = count(groups,[(int(j),int(mass[j])) for j in np.flatnonzero(mass)])
        if 0<multiplicity<=stats['worlds']:
            return
    raise ValueError('unsupported compressed profile')


def price(stats,n,expected_acquisition):
    branch,profiles = stats['branches'],stats['profiles']
    f.check(0<=profiles<=branch<=9000 and stats['slide_unknown'] is True,'limits')
    method = stats['method']
    units = n
    if method!='static':
        units += (n+192)*568+(57+branch)*n
        if method=='snap_grouped':
            units += (profiles+2*468)*192
        else:
            units += 96*n+33*(n+192)
            if method=='slide_regularized':
                units += (1361+stats['beam']+24)*n
    f.check(stats['acquisition']==expected_acquisition,'purchase work')
    f.check(stats['words']==units and units+expected_acquisition<=10**7,'price')
    return units


def inspect(source,row):
    g,k,b = [source[name] for name in ('group','kind','policy')]
    f.check([row[name] for name in ('group','kind','policy')]==[g,k,b],'membership')
    x,labels = zip(*source['paid'])
    values = f.values(x).astype(int)
    test = r.goals(g)
    held = np.vstack([f.values(test[:64]),f.values(test[64:])])
    law = r.device(g,k)
    f.check(r.readings(law,values).tolist()==list(labels),'source')
    gold = r.readings(law,held).tolist()
    details = {}
    units = 0
    for n in (16,32):
        key = str(n)
        s = row['stats'][key]
        spec = row['specs'][key]
        method = s['method']
        acquisition = source['history'][n-3]['cost']
        units += price(s,n,acquisition)
        y = abs(np.array(labels[:n])-labels[0])
        if np.array_equal(np.rint(values[:n,568]*1000/24),y):
            f.check(method=='static' and spec==[[568,1.]],'static')
            f.check(not s['branches'] and not s['profiles'] and not s['worlds'],'static costs')
        else:
            matrix = values[:n,:468]
            scales = scale_test(y,8,64)
            f.check(len(scales)==s['snap_scales'],'switch scales')
            total,calls,answers,groups = enumerate_profiles(matrix,y,targets=scales)
            f.check(len(groups)==s['snap_signatures'],'switch signatures')
            f.check(s['profiles']<=256*len(scales) and s['worlds']>=s['profiles'],'occupation')
            f.check(s['worlds']<=math.comb(468,8)*8**8,'population')
            f.check(scales or not (s['branches'] or s['capped']),'no denominator')
            if not s['capped']:
                f.check(total is not None and s['worlds']==total and s['profiles']==len(answers),
                        'complete profiles')
            else:
                f.check(s['branches']>=min(9000,max(200,9000//len(scales))) or s['profiles']>=256,
                        'cap accounting')
                if total is not None:
                    f.check(total>=s['worlds'] and len(answers)>=s['profiles'],'lower bound')
            if s['profiles']:
                f.check(method=='snap_grouped','grouped')
                check_grouped(matrix,y,spec,s,groups)
                if not s['capped']:
                    f.check(center(groups,answers)==spec,'group choice')
            else:
                f.check(not s['worlds'],'empty profiles')
                is_slide = not s['capped']
                f.check(method==('slide_regularized' if is_slide else 'snap_unresolved'),'fallback')
                f.check(spec==compressed(values[:n,:568],y,is_slide,s),'fallback fit')
            if k=='snap':
                true_den = sum(w for j,w in law[0])
                f.check(true_den in scales and (total is None or total>0),'missing witness')
                details[n] = [s['profiles'],s['worlds'],s['capped'],len(answers),total,calls]
        cap = row['caps'][key]
        expected = {t:r.output(row['specs'][t],values[:n],held,labels[:n])
                    for t in (('16',) if n==16 else ('16','32'))}
        errors = {t:abs(np.array(v[3])-gold) for t,v in expected.items()}
        f.check(cap['gold']==gold and cap['outputs']==expected,'deploy')
        f.check(cap['score']=={t:int((e<=20).sum()) for t,e in errors.items()} and
                cap['mae']=={t:float(e.mean()) for t,e in errors.items()},'endpoint')
    f.check(units+acquisition<=10**7,'cumulative work')
    return units+acquisition,details


def verify():
    source,rows,digest = dataset()
    f.check(sha256(r.decode()).hexdigest()=='1572e383f8958b39aebf325360cd6614f0a21fab4f88d9097afe087fc5b8bffc',
            'unreviewed pilot')
    f.check(len(rows)==len(source)==48,'length')
    checks = [inspect(s,q) for s,q in zip(source,rows,strict=True)]
    score = {}
    for k in r.KINDS:
        for b in r.BUYERS:
            reports = [q['caps'] for q in rows if q['kind']==k and q['policy']==b]
            score[k+'_'+b] = [sum(cap[n]['score'][spec] for cap in reports)
                              for n,spec in [('16','16'),('32','16'),('32','32')]]
    return dict(input_sha=digest,scores=score,peak_cumulative=max(c for c,_ in checks),
                total_cumulative=sum(c for c,_ in checks),
                profiles={str(i):item for i,(_,item) in enumerate(checks) if item})


if __name__=='__main__':
    print(json.dumps(verify(),sort_keys=True))
