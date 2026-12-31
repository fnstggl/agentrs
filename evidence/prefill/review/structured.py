"""Structured purchases of prefilled field values. The only device access is ask(list)."""
import json
from pathlib import Path

LEVEL = (6,0,0,6,0,0,0)
ORDINARY = [i for i in range(21) if i%7!=5]
MEAN = [5,12,19]
OPEN = [[1],[1,12]]


def probe(reader,keys,values):
    if not 1<=len(keys)==len(values)<=3:
        raise ValueError('write count')
    return [0]+[7*(b+1)+v for b,v in zip(keys,values,strict=True)]+[LEVEL[reader%7],154+reader]


def schedule():
    shared = [probe(i,[0,1,2],[1,2,4]) for i in ORDINARY]
    shared.extend(probe(i,[0,1,2],[2,4,6]) for i in MEAN)
    extra = [probe(i,[j+3,j+9,j+15],[1,2,4]) for j,i in enumerate(ORDINARY[:6])]
    extra.extend(probe(i,[j+3,j+10,j+17],[4,1,2]) for j,i in enumerate(ORDINARY[6:9]))
    return [x.copy() for x in OPEN]+shared+extra


if __name__=='__main__':
    print(json.dumps(schedule(),separators=(',',':')))


def extension_count(groups,options,writers):
    """Exact pattern counts for one representative, with 'hit' fixing its group."""
    from math import comb,prod
    others = 7-len(groups)
    free = [j for j in options if j not in writers]
    answers = [0]*(1<<len(writers))
    # Each candidate writer under test can use the targeted group.
    # Exclude each subset of unobserved slots in turn.
    for missing in range(others+1):
        def ways(j):
            return len(options[j])+(others-missing if j>=3 else 0)
        base = (-1)**missing*comb(others,missing)*prod(ways(j) for j in free)
        for mask in range(len(answers)):
            answers[mask]+=base*prod(ways(j)-1 for i,j in enumerate(writers) if not mask>>i&1)
    if min(answers)<0 or not sum(answers):
        raise ValueError('empty conditional support')
    return answers


def exposure(k):
    return sum(21**(10-h)*(21**h-(21-k)**h) for h in (5,7,9,10))


def choose(groups,known,options,total):
    proposals = []
    for g,rows in sorted(groups.items()):
        reader = min(rows,key=lambda i:(i in MEAN,i))
        size = 2 if total and reader in MEAN else 3
        # The most constrained writers have weakly larger hit probability.
        choices = [j for j,v in options.items() if g in v]
        choices.sort(key=lambda j:(len(options[j])+(7-len(groups) if j>=3 else 0),j))
        keys = choices[:size]
        if not keys:
            continue
        counts = extension_count(groups,options,keys)
        k = sum(target==g for target in known.values())
        weight = sum(5 if i in MEAN else 6 for i in rows)
        score = 0
        for mask,mass in enumerate(counts):
            recovered = min(mask.bit_count(),2 if total else 1)
            score+=mass*weight*(exposure(k+recovered)-exposure(k))
        proposals.append([g,reader,keys,score,counts])
    if not proposals:
        return None,[]
    return max(proposals,key=lambda item:item[3]),proposals


def active(ask):
    """Return (words, original replies, decision records). No state across calls."""
    x,y,records = [],[],[]
    fallback = schedule()
    def buy(word,stage,**detail):
        records.append(dict(stage=stage,**detail))
        x.append(word.copy())
        z=ask(word.copy())
        if type(z) is not int or not 0<=z<=6:
            raise ValueError('invalid rating')
        y.append(z)
        return 6-z if y[0]==5 else z
    def askgroup(reader,writers,values,stage,**detail):
        raw = buy(probe(reader,writers,values),stage,**detail)
        return 6-raw if reader%7 in (3,6) else raw
    def finish(reason):
        while len(x)<32:
            buy(fallback[len(x)],reason)
        return x,y,records

    if buy(OPEN[0],'literal')!=1:
        raise ValueError('initial literal')
    if buy(OPEN[1],'isolated')!=1:
        return finish('shift')
    groups = {}
    observed = {}
    def add(g,reader):
        groups.setdefault(g,[]).append(reader)
        if len(groups[g])>3:
            raise ValueError('unbalanced replies')

    # The high bit of a nonzero reading is the largest linked anchor.
    for i in ORDINARY:
        u = askgroup(i,[0,1,2],[1,2,4],'cluster')
        if u:
            g = u.bit_length()-1
            if observed.setdefault(g,u)!=u:
                raise ValueError('inconsistent cluster')
            add(g,i)
        if sum(map(len,groups.values()))==9:
            break

    total = True if any(v in (3,5,6) for v in observed.values()) else None
    need = {g:3-len(v) for g,v in groups.items() if len(v)<3}
    if not groups:
        # Anchor 2 necessarily reaches all three mean readers unless memory is absent.
        u = askgroup(MEAN[0],[2,2],[2,2],'mean-or-empty')
        if not u:
            return finish('empty')
        total = u==2
        groups[2]=MEAN.copy()
    elif need:
        # Every remaining positive belongs to a partial cluster. A wholly new
        # one would require three remaining readers in addition to this demand.
        for i,reader in enumerate(MEAN):
            candidates = [g for g in sorted(need) if need[g]]
            if not candidates:
                break
            if len(candidates)==1 and need[candidates[0]]==len(MEAN)-i:
                groups[candidates[0]].extend(MEAN[i:])
                break
            u = askgroup(reader,candidates,[2,4,6][:len(candidates)],'fill',labels=candidates)
            if u:
                g=candidates[u-1]
                add(g,reader)
                need[g]-=1
    elif 2 not in groups:
        groups[2]=MEAN.copy()
    elif len(groups)<3:
        missing = sorted(set(range(3))-set(groups))
        u = askgroup(MEAN[0],missing,[2,4][:len(missing)],'absent',labels=missing)
        if u:
            groups[missing[u.bit_length()-1]]=MEAN.copy()
            if u==3:
                total=True
    if any(len(v)!=3 for v in groups.values()):
        raise ValueError('missing readers')

    known = {g:g for g in groups}
    options = {w:set(groups) for w in range(3,21)}
    for j in range(3):
        if j in known:
            continue
        possible = {g for g in groups if g>j}
        if len(possible)==1:
            known[j] = next(iter(possible))
        else:
            options[j] = possible
    def resolve(j,g,hit):
        if hit:
            known[j]=g
            del options[j]
        else:
            options[j].discard(g)
            if j<3 and len(options[j])==1:
                known[j]=next(iter(options.pop(j)))
    if total is None:
        # The repeated known writer separates the rules and checks a second link.
        j=0 if 0 in options else 3
        candidates = [g for g in options[j] if any(i in ORDINARY for i in groups[g])]
        g = max(candidates,key=lambda a:(sum(i in ORDINARY for i in groups[a]),-a))
        reader = min(i for i in groups[g] if i in ORDINARY)
        u = askgroup(reader,[g,g,j],[1,1,4],'mode',target=g,extra=j)
        if u not in (1,2,4,6):
            raise ValueError('unknown update')
        total = u in (2,6)
        resolve(j,g,u>=4)
    if total and 0 in options:
        # Only possible ambiguity among anchors is writer 0 attached to 1 or 2.
        g = min(observed)
        resolve(0,g,bool(observed[g]&1))
    while len(x)<32:
        chosen,proposals = choose(groups,known,options,total)
        if chosen is None:
            return finish('covered')
        g,reader,keys,_,_ = chosen
        floor = reader in MEAN
        values = ([2,4,6] if floor else [1,2,4])[:len(keys)]
        u = askgroup(reader,keys,values,'extend',total=total,target=g,proposals=proposals)
        if total:
            for j,b in enumerate(keys):
                if j==0 and not floor and u==6:
                    continue
                resolve(b,g,bool(u>>j&1))
        else:
            winner = u-1 if floor else u.bit_length()-1
            for j,b in enumerate(keys):
                if j>=winner:
                    resolve(b,g,j==winner)
    return x,y,records
