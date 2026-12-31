"""Oracle and witness checks. No inference code."""
from time import process_time, monotonic
from resource import getrusage, RUSAGE_SELF
from pathlib import Path
from .host import source, goals, effects, KINDS, validate, charges
from lab.aliases import build, execute, pack
from work.route import digest, canonical, require, commit_once


def score_bound(bits,labels):
    counts = [[0,0],[0,0]]
    for b,y in zip(bits,labels,strict=True):
        counts[b][y] += 1
    return sum(map(min,counts))


def proofs():
    # Only one clause differs in its negative. The setting 7 activates the
    # first pair in one world and disables it in the other.
    left = [[0,1,2],[3,4,5],[6,7,8],[9,10,11]]
    right = [[0,1,5],[3,4,2],[6,7,8],[9,10,11]]
    w = [[[0]],[[1,0,7],[0,1],[1]]]
    for word in w:
        validate(word,5)
    singles = [[0,0],[0,0]]
    joint = 0
    for label,rule in enumerate([left,right]):
        for sign in range(2):
            clean = [effects(('Subscribe',rule,sign),word)[1] for word in w]
            for a in range(2):
                for b in range(2):
                    p = (15 if a==clean[0] else 1)*(15 if b==clean[1] else 1)
                    singles[0][label] += p*a
                    singles[1][label] += p*b
                    joint += p*int(a^b==label)
    require(singles==[[256,256]]*2 and joint==4*226,'joint value')
    # A Copy with no Set leaves every visible mark at zero.
    members = [[[1,0,v],op,[target]] for op,target in [([0,1],1),([1,1],0)] for v in (0,3)]
    for word in members:
        validate(word,5)
    replies = {}
    for k in ('Keep','Subscribe','Share'):
        initial = (k,left,0)
        reps = [effects(initial,word) for word in members]
        require(all(t[0][0]==[0]*4 for t in reps),'visible prefix')
        expected = [t[1] for t in reps]
        raw = build(k,left if k!='Keep' else []).dump()
        require(execute(raw,members).tolist()==expected,'witness')
        replies[k] = expected
    require(list(replies.values())==[[0]*4,[0,1,0,0],[0,1,0,1]],'split')
    return dict(two_rules=[left,right],measures=w,single_one_counts_per_512=singles,
                joint_optimal=[joint,1024],known_keep_rewards=[1,.99,.98],
                witness=members,raw=replies)


def panel(g,k,words):
    spec = source(g,k)
    program = build(k,spec[1] if k in KINDS[3:] else [])
    raw = program.dump()
    truth = [effects(spec,w)[1] for w in words]
    bits = execute(raw,words)
    require((bits^spec[2]).tolist()==truth,'oracle')
    require(int(sum((bits^spec[2]^1)==truth))==0,'inverted sentinel')
    checks = []
    values = []
    if g==96100:
        for w in words:
            for t,v in enumerate(effects(spec,w)[0]):
                for i,bit in enumerate(v):
                    checks.append(w[:t+1]+[[i]])
                    values.append(bit)
        require(execute(raw,checks).tolist()==values,'internal trajectory')
    base = execute(build('Keep').dump(),words)
    return dict(g=g,k=k,sign=spec[2],marks=len(checks),nodes=len(program.ops),
                digest=digest(raw.encode()),bytes=len(raw),cells=len(program.initial),
                hits=len(truth),inverted=0,snapshot=int(sum((base^spec[2])==truth)),
                irreducible=score_bound(base,truth),target=''.join(map(str,truth)),
                start=''.join(map(str,base)),inputs=digest(canonical(words)),
                longest=max(map(lambda w:len(pack(w)),words)),work=charges(words))


def main():
    start,clock = process_time(),monotonic()
    out = dict(checks=proofs(),rows=[])
    for g in range(96100,96108):
        words = goals(g)
        require(len(words)==128 and min(map(len,words))>=9 and max(map(len,words))==13,'depth')
        for k in KINDS:
            out['rows'].append(panel(g,k,words))
    for k in KINDS:
        print(k,{h:sum(row[h] for row in out['rows'] if row['k']==k) for h in
                  ('marks','hits','snapshot','irreducible')})
    print(digest(canonical(out)))
    commit_once(Path(__file__).with_name('checks.json'),canonical(out)+b'\n')
    print(process_time()-start,monotonic()-clock,getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    main()
