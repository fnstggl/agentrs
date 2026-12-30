"""Check finite-input conditional effects using purchased prefixes and certified support."""
from collections import Counter,defaultdict
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import product
from math import ceil, floor
from pathlib import Path
from random import Random
import base64
import json
import lzma
import sys

import numpy as np

BUYERS = ('credit','single','direct','plan','pair')
KINDS = ('dose','recovery')
SIZES = ('iid','smooth')
NAMES = ('live','medoid','optimal','late_fit','late_optimal')
D = 192**48


def seal(obj):
    return sha256(json.dumps(obj,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()


def unpack(path):
    payload = path.read_bytes()
    manifest = path.parent/(path.name.split('-')[0]+'.sha256')
    recorded = {Path(k).name:v for v,k in (row.split() for row in manifest.read_text().splitlines())}
    assert sha256(payload).hexdigest()==recorded[path.name]
    return json.loads(lzma.decompress(base64.b64decode(payload.strip(),validate=True)))


def stream(h,tag,n,width):
    r = Random(f'strip/{h}/{tag}')
    return [[r.randrange(192) for _ in range(width)] for _ in range(n)]


def questions(h):
    first = [[192]*32] + [[a for t in w for a in (t,192)] for w in stream(h,'start',7,16)]
    later = stream(h,'late',16,32)
    rng = Random(f'strip/{h}/passes')
    structured = []
    for _ in range(512):
        q = []
        for _ in range(3):
            height = rng.randrange(12)
            q.append(height)
            for x in range(1,16):
                height = max(0,min(11,height+rng.randrange(3)-1))
                q.append(12*x+height)
        structured.append(q)
    return first,later,stream(h,'fresh',512,48)+structured


def col(a,b):
    return sum(1<<y for y in range(12) if abs(y-a)<=1 or abs(y-b)<=1)


UNION = defaultdict(list)
for pair in product(range(12),repeat=2):
    UNION[col(*pair)].append(pair)
TRANS = [Counter(max(0,min(11,x+d)) for d in (-1,0,1)) for x in range(12)]


@lru_cache(None)
def count_paths(mask,width=16):
    # Sum suffix multiplicity backwards over all ordered pairs of centers.
    suffix = None
    for x in reversed(range(width)):
        pairs = UNION[mask>>(12*x)&4095]
        if suffix is None:
            suffix = dict.fromkeys(pairs,1)
        else:
            suffix = {(a,b):sum(w*TRANS[a][c]*TRANS[b][d] for (c,d),w in suffix.items())
                      for a,b in pairs}
    return sum(suffix.values())


def material(spec):
    a,b,m = spec
    assert type(m) is int and m in (0,1)
    for path in (a,b):
        assert len(path)==16 and all(type(v) is int and 0<=v<=11 for v in path)
        assert all(abs(i-j)<=1 for i,j in zip(path,path[1:]))
    return sum(col(u,v)<<(12*x) for x,(u,v) in enumerate(zip(a,b))),m


def answer(profile,word):
    bits,mode = profile
    total,last = 0,False
    for i in word:
        hit = bool(bits & (1<<i))
        total += int(hit and not (mode and last))
        last = hit
    return total


def inputs_only(before,fit,resolved,h,k,b,first):
    rows = before['paid']
    assert (before['group'],before['kind'],before['buyer'])==(h,k,b)
    assert len(rows)==16 and rows[0][1]==0 and [q for q,y in rows[:8]]==first
    for q,y in rows:
        assert len(q)==32 and all(type(t) is int and 0<=t<=192 for t in q)
        assert type(y) is int and 0<=y<=32
    assert len(before['log'])==8
    for j,event in enumerate(before['log'],8):
        choice = event['decision']
        assert seal(choice)==event['seal'] and choice['question']==rows[j][0]
        assert choice['prefix']==seal(rows[:j])
    sig = seal(rows)
    assert sig==before['lock']['paid']==fit['paid']==resolved['paid']==fit['exact']['paid']
    assert seal(fit)==before['lock']['seal'] and fit['head']==0 and fit['keep'] is False
    old = material([[5]*16,[5]*16,0])
    assert any(answer(old,q)!=y for q,y in rows)
    live = fit['raw']['pooled']
    assert live==fit['programs'][fit['solver']['selected']]
    return rows,material(live)


def audit_support(stats,rows,extra):
    expected = dict(trials=100000000,reverse=50000000,cap=256,units=0) if extra else dict(
                    trials=12000000,reverse=6000000,cap=48,units=2500000)
    assert stats['parameters']==expected
    assert seal(stats['witnesses'])==stats['digest']
    profiles = [material(g) for g in stats['witnesses']]
    assert len(profiles)==len(set(profiles))==len(stats['weights'])==stats['count']
    for p,w in zip(profiles,stats['weights']):
        assert type(w) is int and w>0 and w==count_paths(p[0])
        assert all(answer(p,q)==y for q,y in rows)
    counts = [sum(m==mode for _,m in profiles) for mode in (0,1)]
    assert counts==stats['by_mode'] and len(stats['modes'])==2
    finished = []
    for m,log in enumerate(stats['modes']):
        assert m==log['mode'] and counts[m]==log['count']
        assert log['sat']['status']=='unused'
        calls = log['native']
        assert 1<=len(calls)<=2 and calls[0]['reverse'] is False
        if len(calls)==2:
            assert calls[0]['count']==0 and calls[0]['stop'] and calls[1]['reverse']
        last = calls[-1]
        for run in calls:
            limit = expected['reverse' if run['reverse'] else 'trials']
            assert 0<=run['accepted']<=run['trials']<=limit
            assert 0<=run['count']<=expected['cap']
            assert run['stop'] in ('','trials','support')
            if run['stop']=='support':
                assert run['count']==expected['cap']
            if run['stop']=='trials':
                assert run['trials']==limit
        assert last['count']==counts[m]
        assert log['complete']==(last['stop']=='')
        finished.append(log['complete'])
    assert stats['complete']==all(finished)
    assert sum(v['trials'] for log in stats['modes'] for v in log['native'])==stats['trials']
    return profiles


@lru_cache(None)
def equality(x,y,z,a,b,width=48):
    """Integer counts by last hit bits and signed difference in readings."""
    sizes = (192-x-y-z,x,y,z)
    assert min(sizes)>=0
    before = [[1],[0],[0],[0]]
    for _ in range(width):
        after = []
        for v,n in enumerate(sizes):
            shifted = []
            for u,previous in enumerate(before):
                left = bool(v&1) and not (a and u&1)
                right = bool(v&2) and not (b and u&2)
                shift = int(left)-int(right)
                shifted.append([0]*(1+shift)+previous+[0]*(1-shift))
            after.append([n*(i+j+k+l) for i,j,k,l in zip(*shifted)])
        before = after
    assert sum(map(sum,before))==192**width
    return sum(v[width] for v in before)


def medoid(ids,profiles,weights):
    # Selection sees the law of uniform inputs only.
    score = {i:D*weights[i] for i in ids}
    for pos,i in enumerate(ids):
        for j in ids[:pos]:
            u,m = profiles[i]
            v,n = profiles[j]
            (a,x),(b,y) = sorted(((m,(u&~v).bit_count()),(n,(v&~u).bit_count())))
            count = equality(x,y,(u&v).bit_count(),a,b)
            score[i] += weights[j]*count
            score[j] += weights[i]*count
    first = max(ids,key=lambda i:(score[i],weights[i],-i))
    return first,score[first]


def counts(profile,words):
    bits,mode = profile
    byte = np.frombuffer(bits.to_bytes(24,'little'),dtype=np.uint8)
    events = np.unpackbits(byte,bitorder='little')[words]
    if mode:
        events[:,1:] &= (1-events[:,:-1])
    return events.sum(axis=1).tolist()


def evaluate(stats,profiles,live,later,inputs):
    weights = stats['weights']
    total = sum(weights)
    assert total>0
    ids = list(range(len(profiles)))
    representative,agreement = medoid(ids,profiles,weights)
    assert representative==stats['selected'] and agreement/(D*total)==stats['agreement']
    cells = defaultdict(list)
    for i,p in enumerate(profiles):
        cells[tuple(answer(p,q) for q in later)].append(i)
    branches = []
    for key,group in cells.items():
        choice,_ = medoid(group,profiles,weights)
        branches.append(dict(replies=list(key),ids=group,choice=choice))
    # Only after all choices have been fixed, evaluate the supplied finite design.
    words = np.asarray(inputs)
    assert words.shape==(1024,48) and words.min()>=0 and words.max()<192
    predictions = [counts(p,words) for p in profiles]
    fixed = counts(live,words)
    result = dict(branches=branches)
    for name,start in zip(SIZES,(0,512)):
        values = dict.fromkeys(NAMES,0)
        for t in range(start,start+512):
            merged = Counter()
            best,late = 0,0
            for branch in branches:
                bins = Counter()
                for i in branch['ids']:
                    bins[predictions[i][t]] += weights[i]
                best += max(bins.values())
                late += bins[predictions[branch['choice']][t]]
                merged.update(bins)
            ceiling = max(merged.values())
            assert sum(merged.values())==total and ceiling<=best and late<=best
            values['live'] += merged[fixed[t]]
            values['medoid'] += merged[predictions[representative][t]]
            values['optimal'] += ceiling
            values['late_fit'] += late
            values['late_optimal'] += best
        result[name] = dict(total=total*512,**values)
    return result


def limits(rows,axis):
    missing = sum(x is None for x in rows)
    denominator = len(rows)
    totals = {k:sum((Fraction(v[axis][k],v[axis]['total']) for v in rows if v is not None),
                    Fraction()) for k in NAMES}
    out = {k:(value,value+missing) for k,value in totals.items()}
    extra = totals['late_fit']-totals['optimal']
    info = totals['late_optimal']-totals['optimal']
    out['late_minus_ceiling'] = (extra-missing,extra+missing)
    out['information'] = (info,info+missing)
    return {k:(lo/denominator,hi/denominator) for k,(lo,hi) in out.items()}


def rounded(rows,axis):
    scale = 10**10
    return {name:[floor(lo*scale)/scale,ceil(hi*scale)/scale]
            for name,(lo,hi) in limits(rows,axis).items()}


def load(root,h,staged):
    results = unpack(root/f'resolve-{h}.xz.b64')
    assert [(r['group'],r['kind'],r['buyer']) for r in results]==[
        (h,k,b) for k in KINDS for b in BUYERS]
    if not staged:
        raw = unpack(root/f'market-{h}.xz.b64')
        assert len(raw)==4 and all(c['group']==h for c in raw)
        market = {c['kind']:c for c in raw}
    for record in results:
        k,b,sig = record['kind'],record['buyer'],record['paid']
        if staged:
            cache = root/'.cache'
            before = json.loads((cache/f'measure-{h}-{k}-{b}-16.json').read_bytes())
            fit = json.loads((cache/f'mfit-{h}-{k}-{sig}.json').read_bytes())['fit']
        else:
            before = market[k]['paths'][b]['before']
            fit = market[k]['fits'][sig]
        yield record,before,fit


def audit(root,staged=False):
    by = defaultdict(list)
    counts = defaultdict(list)
    seen = {}
    unknown,expanded = [],[]
    turns = branches = checked = extended = 0
    for h in range(100,108):
        first,later,inputs = questions(h)
        for r,before,fit in load(root,h,staged):
            k,b = r['kind'],r['buyer']
            rows,live = inputs_only(before,fit,r,h,k,b,first)
            stats = fit['exact']['stats']
            profiles = audit_support(stats,rows,False)
            assert (r['extra'] is None)==stats['complete']
            if r['extra'] is not None:
                extra = r['extra']
                supplied = audit_support(extra,rows,True)
                assert set(profiles)<=set(supplied)
                stats,profiles = extra,supplied
                expanded.append([h,k,b])
                extended += stats['trials']
            assert stats['complete']==r['complete'] and r['count']==len(profiles)
            values = None
            if r['complete']:
                assert profiles and seen.setdefault(r['paid'],profiles)==profiles
                values = evaluate(stats,profiles,live,later,inputs)
                checked += 1
                turns += len(profiles)
                branches += len(values['branches'])
            else:
                unknown.append([h,k,b])
            assert values==r['values'], (h,k,b)
            by[b].append(values)
            by[k+'/'+b].append(values)
            counts[k+'/'+b].append(len(profiles) if values is not None else None)
    if not staged:
        summary = json.loads((root/'resolution.json').read_bytes())
        assert extended==summary['extra_trials']
        assert set(summary['cells'])==set(counts)
        for name,sizes in counts.items():
            cell = summary['cells'][name]
            assert cell['counts']==sizes and cell['missing']==sizes.count(None)
            assert cell['extra']==sum(k+'/'+b==name for _,k,b in expanded)
            for axis in SIZES:
                for measure,interval in limits(by[name],axis).items():
                    assert all(abs(float(x)-y)<1.e-12 for x,y in
                               zip(interval,cell[axis][measure],strict=True))
    cells = {key:dict(missing=values.count(None),n=len(values),
                      **{axis:rounded(values,axis) for axis in SIZES}) for key,values in by.items()}
    return dict(checked=checked,branches=branches,profiles=turns,unique_prefixes=len(seen),
                unknown=unknown,expanded=expanded,extended_trials=extended,cells=cells)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('run with assertions enabled')
    root = Path(__file__).resolve().parent
    if root.name=='review':
        root=root.parent
    args = [v for v in sys.argv[1:] if v!='--staged']
    if args:
        root=Path(args[0])
    print(json.dumps(audit(root,'--staged' in sys.argv),sort_keys=True,separators=(',',':')))
