"""Regenerate both paid columns and the planted exception intervention."""
from collections import Counter
from itertools import combinations
from pathlib import Path
from random import Random
import argparse
import json
import math
from council.review import practice_read as prior
check=prior.check


def rules(h,i):
    seed=5100000+10000*h+i
    draw=Random(seed)
    rank=[0]+prior.sample(draw,12)
    permit=draw.getrandbits(1)
    quiet=prior.LEVELS[draw.randrange(3)]
    active=100-prior.LEVELS[draw.randrange(3)]
    flip=draw.getrandbits(1)
    prices=(100-quiet,100-active) if flip else (quiet,active)
    baseline=[sum(1<<j for j in range(13) if r>rank[j]) for r in rank]
    local=baseline.copy()
    mutate=Random(5900000+10000*h+i)
    level=8*mutate.randrange(4)
    changes=0
    for a,b in combinations(range(1,13),2):
        if prior.signs(mutate.random(),level):
            local[a]^=1<<b
            local[b]^=1<<a
            changes+=1
    return seed,permit,flip,prices,baseline,local,level,changes


def replies(x,draw,permit,prices,masks):
    y=[]
    for word,u in zip(x,draw,strict=True):
        row=[]
        incumbent=0
        for t,v in enumerate(u):
            new=word[t+1]
            rivals=1<<word[incumbent]
            if permit:
                rivals|=1<<word[t]
            allowed=new!=word[incumbent] and bool(rivals&masks[new])
            if allowed:
                incumbent=t+1
            row.append(prior.signs(v,prices[allowed]))
        y.append(row)
    return y


def regenerate(h,i):
    seed,permit,flipped,prices,base,other,level,changes=rules(h,i)
    x=prior.words(seed)
    r=Random(seed+400000)
    uniforms=[[r.random() for _ in range(8)] for _ in range(32)]
    first=replies(x,uniforms,permit,prices,base)
    second=replies(x,uniforms,permit,prices,other)
    check(first[:2]==second[:2] and prior.targets((x,first))[2]==prior.targets((x,second))[2],
          'common opening and route labels')
    if not changes:
        check(first==second,'empty intervention')
    # A tournament with all distinct outdegrees must be transitive.
    # Strip its unique all-winning vertex, then induct on the remainder.
    cyclic=len(set(mask.bit_count() for mask in other[1:]))<12
    facts=dict(reversed_pairs=changes,intervened=int(changes>0),cycles=int(cyclic),
               changed_tapes=int(first!=second),orientation_errors=int(flipped!=prior.invert(second)),
               changed_bits=sum(a!=b for u,v in zip(first,second) for a,b in zip(u,v)),
               changed_duels=sum(a[0]!=b[0] for a,b in zip(first[16:30],second[16:30])))
    facts['level_'+str(level)]=1
    return [x,first],[x,second],facts


def ledgers(folder):
    ledgers=[prior.archive(folder/(tag+'.json.gz')) for tag in ('practice','exceptions')]
    for lines in ledgers:
        check([(t['h'],t['part']) for t in lines]==[(h,k) for h in range(8) for k,_,_ in prior.PARTS],
              'split membership')
    return ledgers


def section(h,part,books,cache=None):
    name,start,stop=prior.PARTS[part]
    records=[log[2*h+part] for log in books]
    blocks=[[],[]]
    costs=[]
    stats=Counter()
    for i in range(start,stop):
        x,y,facts=regenerate(h,i)
        stats.update(facts)
        for slot,item in enumerate((x,y)):
            blocks[slot].append(item)
            check(prior.digest(item)==records[slot]['units'][i-start],'unit digest')
        if cache is not None:
            raw=(cache/'exceptions'/str(h)/f'{i}.json').read_bytes()
            row=json.loads(raw)
            check(raw==prior.canonical(row) and row['paid']==y and
                  (row['h'],row['i'])==(h,i),'saved unit')
            prior.meter(row['cost'])
            costs.append(row['cost'])
    for block,r in zip(blocks,records):
        prior.meter(r)
        check(r['prices']==prior.prices(32*len(block)) and len(block)==len(r['units'])
                and prior.digest(block)==r['sha'],'batch and charges')
    if costs:
        for t in ('cpu','wall'):
            check(sum(c[t] for c in costs)==records[1][t],'timing')
        check(max(c['kib'] for c in costs)==records[1]['kib'],'memory')
    return blocks,stats


def audit(folder,cache=None):
    books=ledgers(folder)
    summary={'train':Counter(),'validate':Counter()}
    charges=Counter()
    targets=[]
    for h in range(8):
        for part,(label,start,stop) in enumerate(prior.PARTS):
            blocks,facts=section(h,part,books,cache)
            charges.update(books[1][2*h+part]['prices'])
            summary[label].update(facts)
            targets.append([h,label,*[prior.digest([prior.targets(row) for row in block])
                                      for block in blocks]])
    return dict(sha=[prior.digest(ledger) for ledger in books],stats=summary,new_charges=charges,
        paired_charges=charges+charges,target_digests=targets,
        meters=dict(cpu=math.fsum(c['cpu'] for c in books[1]),
                    wall=math.fsum(c['wall'] for c in books[1]),
                    peak_kib=max(c['kib'] for c in books[1])))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,default=Path('council'))
    parser.add_argument('--cache',type=Path)
    args=parser.parse_args()
    print(prior.canonical(audit(args.source,args.cache)).decode())
