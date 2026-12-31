"""Post hoc diagnostic of cold search on paid reservation schedules."""
from collections import Counter
from functools import lru_cache
import itertools
import math
from pathlib import Path
import sys

import numpy as np

if __package__:
    from . import bench_records as r,bench_ambiguity as perturb,bench_vm as vm
else:
    import bench_records as r,bench_ambiguity as perturb,bench_vm as vm

h = r.h
check = h.check


def observations(x,y):
    flip = y[0][0]
    return tuple(tuple((j,v^flip) for j,v in zip(a,b,strict=True) if j)
                 for a,b in zip(x,y,strict=True))


def objective(m,data):
    """Independently sum weighted ranks using Hall admission on observed acceptances."""
    kind = m[0]
    cap = 9 if kind=='reserve' else 10
    missed = extra = 0
    for w in data:
        accept = []
        for j,y in w:
            if y:
                accept.append(j)
            elif len(accept)<cap:
                extra += h.play(accept+[j],m)[-1]
        missed += len(accept)-sum(h.play(accept,m))
    return 2*missed+extra


def forms(data,cap):
    terms = Counter()
    for w in data:
        accept = []
        for j,y in w:
            if y:
                accept.append(j)
            elif len(accept)<cap:
                terms[tuple(sorted(accept))] -= 1
                terms[tuple(sorted(accept+[j]))] += 1
        terms[tuple(sorted(accept))] -= 2
    keys = [s for s,v in terms.items() if v and s]
    return len(keys),sum(len(set(w)) for w in keys)


def eligible_modes(data):
    modes = {'reserve','fill'}
    for w in data:
        accepted = []
        for j,y in w:
            if y:
                accepted.append(j)
            else:
                if j not in accepted and len(accepted)<2:
                    modes.discard('reserve')
                if len(accepted)<2 or (j not in accepted and len(accepted)<3):
                    modes.discard('fill')
        if len(accepted)>9 or len(set(accepted))!=len(accepted):
            modes.discard('reserve')
    return modes


def longer(data):
    count = 144 if len(data)<=16 else 96
    for w in data:
        seen = set()
        for role,bit in w:
            if bit:
                if role in seen or len(seen)>=9:
                    return count
                seen.add(role)
            elif len(seen)<2:
                return count
    return count//2


def counters(w,data,buy,deep=False):
    s = w['search']
    steps,cycles,changes = (9,44,2) if buy else (20,64,5)
    if deep:
        steps,cycles,changes = longer(data),96,8
    check((steps,cycles)==(w['paths_limit'],w['passes_limit']),'limits')
    check(1<=w['retained']==min(w['fits'],72) and 0<=w['exact']<=w['retained'] and
          (w['best']==0)==(w['exact']>0),'bank count')
    check(s['fit_frames']==(1+w['fits']+w['fallback'])*14*len(data),'physical replay')
    check(0<=s['leaves']<=128 and 0<=s['coloring']+s['equality_nodes']<=20000 and
          s['caps']==int(s['coloring']+s['equality_nodes']==20000),'singleton search')
    check(0<=s['accepted']<=s['mutations']<=changes*s['sweeps'] and
          s['coordinates']==s['sweeps']*24 and s['slots']==22*s['coordinates'] and
          0<=s['relocations']<=s['coordinates'],'edge moves')
    if s['paths']==0:
        check(w['first']['kind']=='single' and s['scored_ranks']==s['coordinates_ranks']==
              s['sweeps']==s['problems']==0,'singleton branch')
        return
    modes = eligible_modes(data)
    terms = [forms(data,9 if m=='reserve' else 10) for m in sorted(modes)]
    check(s['paths']==steps*len(modes) and s['problems']==sum(t[0] for t in terms),'term count')
    allowed = [steps*cycles-(cycles//3)*j for j in range(steps//3+1)]
    check(any(sum(v)==s['sweeps'] and sum(q*l for q,(_,l) in zip(v,terms))==s['coordinates_ranks']
              for v in itertools.product(allowed,repeat=len(modes))),'compressed coordinate work')
    baseline = 2*steps*s['problems']
    amount = s['scored_ranks']-baseline
    q = min(k for k,l in terms)
    high = max(k for k,l in terms)
    lower = s['mutations']*q
    if q==high:
        check(amount==lower,'complete term evaluations')
    else:
        check(lower<=amount<=s['mutations']*high and (amount-lower)%(high-q)==0,
              'both family counts')


def calls(t,n,work,buy,chosen=None,deep=False):
    x,y = t['x'][:n],t['y'][:n]
    data = observations(x,y)
    check(n==work['prefix'] and work['invert']==y[0][0],'paid prefix')
    first = vm.released(work['first']['kind'],work['first']['jobs'])
    true_raw = bytes(v^y[0][0] for row in y for v in row)
    def mistakes(m):
        return sum(a!=b for a,b in zip(true_raw,h.evaluate(x,m),strict=True))
    start = h.model('single',[[j%10] for j in range(24)])
    check(work['modulo']==int(mistakes(start)==0),'modulo')
    counters(work,data,buy,deep)
    s = work['search']
    for candidate in (first,) if buy else (first,chosen):
        wrong = mistakes(candidate)
        value = wrong if candidate[0]=='single' else objective(candidate,data)
        check(value==work['best'] and (value==0)==(wrong==0),'rank loss and feasibility')
    tally = Counter(calls=1,failed=int(work['best']>0),attempts=s['sweeps']*(2 if buy else 8 if deep else 5),
                    valid_mutations=s['mutations'],legal_slots=s['slots'],rank_terms=s['scored_ranks'],
                    contractions=s['coordinates_ranks'],full_answers=s['fit_frames'],
                    proxy=s['goal_frames'],menu=s['menu_frames'],cap_hits=s['caps'],
                    singletons=work['modulo'],fallback=work['fallback'])
    if buy:
        check(s['menu_words']==work['offers']+1==(2 if n==2 else 1181) and
              s['menu_frames']==s['menu_words']*work['retained']*14 and s['goal_frames']==0,
              'menu work')
        probs = work['p']
        check(len(probs)==14 and all(0<=v<=1 for v in probs),'forecast range')
        if n==2:
            r.same(t['x'][n],[1,1,11,21,2,12,22,3,13,23,4,14,24,5],'first active probe')
        if work['retained']==1:
            displayed = h.display(h.play(t['x'][n],first),y[0][0])
            check(all(abs(a-b)<1.e-12 for a,b in zip(displayed,probs)),'singleton forecast')
        hits = Counter(j for w in x for j in w)
        unique = dict.fromkeys(t['x'][n])
        novelty = sum((14-t['x'][n].index(j))*.05/(1+hits[j]) for j in unique)
        entropy = work['menu_best']-1.35*sum(u*(1-u) for u in probs)-.16*novelty
        check(-1.e-10<=entropy<=math.log(work['retained'])+1.e-10,'implied discrete entropy')
    else:
        check(work['paid_errors']==wrong and s['menu_words']==s['menu_frames']==0,'fitted error')
        estimate = 0 if work['modulo'] or work['retained']==1 else 192*24*work['retained']
        check(s['goal_frames']==estimate and 0<=work['choice_index']<work['retained'],'selection')
        if not work['choice_index']:
            check(first==chosen,'first selection')
    return tally


# Bit i in an occupancy set represents the occupied benches in mask i.
# The low bit of the integer corresponds to an empty matching.
FREE = [sum(1<<v for v in range(1024) if not v&(1<<i)) for i in range(10)]
SLOT = {(i,j):(FREE[i],1<<i,FREE[j],1<<j) for i,j in h.PAIRS}


def occupancy(data,m):
    """Greedy transversal rank with all placements of each accepted basis retained."""
    choices = [None]+[SLOT[t] for t in m[1]]
    loss = 0
    for w in data:
        states = 1
        positives = 0
        for j,y in w:
            a,u,b,v = choices[j]
            next_states = ((states&a)<<u)|((states&b)<<v)
            if y:
                positives += 1
                if next_states:
                    states = next_states
                else:
                    loss += 2
            elif positives<10:
                loss += int(bool(next_states))
    return loss


def binary_losses(data,options):
    """Evaluate every candidate by binary elimination with separate pivots per word."""
    masks = np.asarray([h.masks(m) for m in options],np.int32)
    top = np.array([v.bit_length() for v in range(1024)])
    losses = np.zeros(len(options),np.int32)
    rows = np.arange(len(options))
    for w in data:
        base = np.zeros((len(options),11),np.int32)
        positives = 0
        for j,y in w:
            v = masks[:,j]
            while True:
                k = top[v]
                previous = base[rows,k]
                if not np.any(previous):
                    break
                v = v^previous
            if y:
                positives += 1
                losses += 2*(k==0)
                base[rows,k] = v
            elif positives<9:
                losses += k!=0
    return losses.tolist()


def terrain(x,y,m,best):
    alternatives = list(perturb.neighbors(m))
    options = [m]+[w for _,w in alternatives]
    data = observations(x,y)
    values = (binary_losses(data,options) if m[0]=='reserve' else
              [occupancy(data,z) for z in options])
    check(len(values)==781 and values[0]==best,'reference loss')
    minimum = min(values[1:])
    worst = max(values)
    index = values[1:].index(minimum)
    move,graph = alternatives[index]
    for target in (index+1,values.index(worst)):
        check(values[target]==objective(options[target],data),'Hall cross-check')
    return dict(better=sum(q<best for q in values[1:]),equal=values[1:].count(best),
                minimum=minimum,example=move,sha=r.digest(values))


def buyer(root,tag):
    tapes,meta = r.tapes(root,tag)
    fits = r.read(root,'fit-'+tag)
    counts,active = Counter(),Counter()
    units = []
    for key,t in tapes.items():
        scores = fits[key]['arms']
        check(t['sha']==fits[key]['sha'],'charged conditions')
        if tag=='rival':
            for n in range(2,32):
                active.update(calls(t,n,t['log'][n]['work'],True))
        for n,method in ((16,'rival'),(32,'rival-cold')):
            chosen = scores[method]
            m = vm.released(chosen['kind'],chosen['jobs'])
            w = chosen['work']
            counts.update(calls(t,n,w,False,m))
            if key[1] not in ('Reserve','Fill'):
                continue
            true,flip = h.world(*key)
            check(objective(true,observations(t['x'][:n],t['y'][:n]))==0,'zero exists')
            bad = h.witness(m,true) is not None
            info = dict(g=key[0],k=key[1],n=n,miss=w['paid_errors'],energy=w['best'],
                        wrong_law=m[0]!=true[0],equivalent=not bad)
            if n==32 and w['best']>0 and m[0]!='single':
                info['neighbors'] = terrain(t['x'],t['y'],m,w['best'])
            units.append(info)
    return dict(buy=active,fit=counts,data=meta['sha'],programs=r.digest(list(fits.values())),units=units)


if __name__=='__main__':
    names = sys.argv[1:] or (*r.FIXED,'rival','mix')
    print(r.canonical({n:buyer(Path('reserve'),n) for n in names}).decode())
