"""Independent legal-support search and replay of conditional receiver proposals."""
from bisect import bisect_left
from collections import Counter,defaultdict
from functools import lru_cache
from heapq import nsmallest
from itertools import combinations,product
import json
from pathlib import Path
from random import Random
import sys

import numpy as np
import torch
import torch.nn.functional as F

from receiver.review import aliases, grade_check as grade, practice_check as lesson
from receiver.review.practice_check import digest,wire,require,load

BUYERS = ('seek','fixed','toggle','entropy')
NETS = {'initial':('live',0),'hundred':('live',5),'thousand':('live',50),'live':('live',500),
        **{k:(k,500) for k in ('blind','single','answer','shuffled')}}
EXTRA = ('receiver/inquiry.py','receiver/review/toggle.cpp','receiver/review/toggle.py',
         'lab/retry_credit.py','receiver/practice.md','receiver/train.py')
FILES = ('receiver/construct.py','receiver/compose.cpp','receiver/compose.md')
ARMS = tuple(NETS)+('equal','random')
G = 26880
ALL = (1<<G)-1
WORDS = G//64
NAMES = ('latch','recheck')
ZERO = """joint_word_positions action_box_pairs draws metadata_goals terminal_evaluations deliveries
proposals duplicates paid_check_steps incompatible ranked refinements selected_id_hits check_draws
check_goals check_id_hits rng_calls""".split()


def nets(root):
    result = {}
    for label,(mode,j) in NETS.items():
        base = root/('paired-'+mode)
        lock = load(base/'lock')
        require(lock['files']==lesson.stamp(lesson.TFILES) and lock['mode']==mode,'snapshot source')
        weights = torch.load(base/f'{j}.pt',weights_only=True,map_location='cpu')
        params = [weights[n] for n in lesson.NAMES]
        expected = load(base/'steps.json')[j-1]['key'] if j else lesson.key(lesson.initialize())
        require(lesson.key(params)==expected,'snapshot hash')
        result[label] = params
    return result


@torch.no_grad()
def infer(params,mode,codes,replies):
    # Three-clause deployment uses the two-clause training reader's truth tables.
    def mlp(n,x):
        y = F.silu(F.linear(x,*params[n:n+2]))
        return F.linear(y,*params[n+2:n+4])
    n = len(codes)
    q = lesson.fields(torch.tensor([codes]))
    matrix = torch.cat([lesson.FIRES[i] for i in q[:3]],1).transpose(1,2)-.25
    state,odds = torch.zeros(1,112,2),torch.zeros(1,1)
    labels = torch.full((1,n),.5) if mode=='blind' else torch.Tensor([replies])
    for _ in range(1 if mode=='single' else 4):
        prob,change,projections = lesson.projection(state,odds,q,3)
        residual = labels-prob
        msg = torch.stack([q[3],labels,*projections,prob,change,residual,
                           odds.sigmoid().expand_as(prob),q[3]*residual],2)
        mail = mlp(0,msg).reshape(n,3,8).transpose(0,1).reshape(1,3*n,8)
        state += mlp(4,torch.cat((state,torch.bmm(matrix,mail)),2))
        odds += mlp(8,msg).sum(1)
    pred,change,_ = lesson.projection(state,odds,lesson.fields(torch.arange(8448)[None]),3)
    tag = digest(b''.join(lesson.data(t) for t in (state,odds,pred,change)))
    v = state.flatten().tolist()+[odds.item()]
    return [round(t*10**5) for t in v],tag


def vocabulary():
    table = {t:i for i,t in enumerate(lesson.TERMS)}
    rules = []
    for nodes in combinations(range(8),6):
        for pairs in aliases.matchings(nodes):
            for flags in product(range(2),repeat=6):
                rules.append(tuple(sorted(table[a,flags[2*k],b,flags[2*k+1]]
                                          for k,(a,b) in enumerate(pairs))))
    require(len(set(rules))==len(rules)==G,'legal matchings')
    columns = np.asarray(sorted(rules),dtype=np.int32)
    f = lesson.FIRES.numpy().astype(bool).T
    hits = np.logical_or.reduce([f[idx] for idx in columns.T]).T.copy()
    require((hits.sum(axis=0)==148).all(),'single-guard cover')
    return columns,hits,[int.from_bytes(a,'little') for a in np.packbits(hits,axis=1,bitorder='little')]


GUARDS,TRUTH,POSITIVES = vocabulary()
RULES = [[list(lesson.TERMS[i]) for i in row] for row in GUARDS]


def membership(qs,bits):
    """For each approval reject incompatible replies and solve for all possible D."""
    direct = np.ones(G,dtype=bool)
    forks = []
    for (x,z,y),c,b in zip(lesson.ROWS[qs].tolist(),qs,bits,strict=True):
        if c<256:
            direct &= TRUTH[x]==b
        else:
            depends = (~TRUTH[x]) & TRUTH[z]
            valid = ((TRUTH[x]&~TRUTH[y])==b)|depends
            forks.append((valid,depends,x,z,b))
    ids = np.flatnonzero(direct)
    possible = ids
    codes = np.zeros(G,dtype=np.uint32)
    for j,(allowed,dependent,*_) in enumerate(forks):
        possible = possible[allowed[possible]]
        codes |= dependent.astype(np.uint32)<<j
    groups = defaultdict(list)
    for a in possible:
        groups[int(codes[a])].append(int(a))

    blocks = []
    stats = dict.fromkeys(ZERO,0)
    stats.update(splits=0,unions=0,pruned=0,peak_per_mode=int(bool(len(ids))))
    used_a,used_d = set(),0
    for mode in (0,1):
        filters = []
        for _,_,x,z,b in forks:
            active = POSITIVES[x] & (POSITIVES[z] if mode else ALL)
            filters.append(active if b else ALL^active)
        matched = {}
        for enabled,owners in groups.items():
            d = ALL
            for i,ok in enumerate(filters):
                if enabled>>i&1:
                    d &= ok
            if d:
                matched.setdefault(d,[]).extend(owners)
        # Separate accounting pass. Prefix partitions do not enter the search.
        current = {ALL:ids} if ids.size else {}
        for (valid,depends,*_),test in zip(forks,filters):
            nxt = {}
            stats['splits'] += len(current)
            for d,subset in current.items():
                allowed = subset[valid[subset]]
                demand = depends[allowed]
                for eligibility,owners in ((d,allowed[~demand]),(d&test,allowed[demand])):
                    if not len(owners) or not eligibility:
                        stats['pruned'] += 1
                    elif eligibility in nxt:
                        stats['unions'] += 1
                        nxt[eligibility] = np.concatenate((nxt[eligibility],owners))
                    else:
                        nxt[eligibility] = owners
            current = nxt
            stats['peak_per_mode'] = max(stats['peak_per_mode'],len(current))
        require({d:sorted(v.tolist()) for d,v in current.items()}==
                {d:sorted(v) for d,v in matched.items()},'approval accounting')
        count = 0
        # The native counter visits D masks in lexicographic order of uint64 words.
        def traversal(d):
            return np.frombuffer(d.to_bytes(G//8,'little'),dtype='<u8').byteswap().tobytes()
        for d in sorted(matched,key=traversal):
            approvals = np.array(sorted(matched[d]),dtype=np.int32)
            packed = np.frombuffer(d.to_bytes(G//8,'little'),dtype='u1')
            choices = np.flatnonzero(np.unpackbits(packed,bitorder='little'))
            blocks.append((mode,approvals,choices))
            count += len(approvals)*len(choices)
            used_a.update(matched[d])
            used_d |= d
        stats[NAMES[mode]] = count
    stats.update(count=stats['latch']+stats['recheck'],approvals=len(used_a),
                 eligibilities=used_d.bit_count(),rectangles=len(blocks),
                 conditioning_word_positions=WORDS*(len(qs)-len(forks)+stats['splits']))
    return blocks,stats


def select(blocks,values):
    require(len(values)==225 and all(type(z) is int and abs(z)<=10**12 for z in values),'weights')
    edge = np.asarray(values[:224],dtype=np.int64).reshape(112,2)
    score = edge[GUARDS].sum(axis=1)
    # Exhaust all eligible approval choices. For each, its tenth D can never
    # reach the top nine. Retain a ninth to expose cutoff ties independently.
    def possibilities():
        for mode,owners,valid in blocks:
            top = valid[np.argsort(-score[valid,1],kind='stable')[:9]]
            tails = [(int(d),int(score[d,1])) for d in top]
            for a in owners.tolist():
                prior = int(score[a,0])+mode*values[224]
                for d,z in tails:
                    yield -prior-z,mode,a,d
    ranked = nsmallest(9,possibilities())
    pool = [[-q,[NAMES[m],RULES[a],RULES[d]]] for q,m,a,d in ranked[:8]]
    ties = (int(len(ranked)>1 and ranked[0][0]==ranked[1][0]),
            int(len(ranked)>8 and ranked[7][0]==ranked[8][0]))
    return pool,ties,score


def meter(blocks,score,bias):
    # Charge the native bounded insertion using the index of the incoming item.
    # The returned counter is diagnostic only and never decides the winner.
    counts = dict(guards=2*G,terms=6*G,mask_words=2*WORDS*len(blocks),side_visits=0,
                  pair_scores=0,comparisons=0,insertions=0)
    def add(buf,value):
        n = len(buf)
        position = bisect_left(buf,value)
        if n==8:
            counts['comparisons'] += 1
            if position==8:
                return
            n = 7
            buf.pop()
        counts['comparisons'] += n-position+int(position>0)
        counts['insertions'] += 1
        buf.insert(position,value)
    def side(idx,role):
        values = (-score[idx,role]*G+idx).tolist()
        best = []
        counts['side_visits'] += len(idx)
        skips = 0
        for value in values:
            if len(best)==8 and value>=best[-1]:
                skips += 1
            else:
                add(best,value)
        counts['comparisons'] += skips
        return [key%G for key in best]
    merged = []
    for mode,owners,valid in blocks:
        aa,dd = side(owners,0),side(valid,1)
        counts['pair_scores'] += len(aa)*len(dd)
        for a in aa:
            for d in dd:
                add(merged,(-int(score[a,0])-int(score[d,1])-mode*bias,mode,a,d))
    return counts


def decode(x,y):
    require(len(x)==len(y) and x[:2]==grade.OPEN and all(type(v) is int and v in (0,1) for v in y),'tape')
    qs = [grade.action(w) for w in x[2:]]
    require(len(set(qs))==len(qs),'repeated action')
    bits = [int(v==y[0]) for v in y[2:]]
    if y[0]!=y[1]:
        require(all(b==int(not (w[-1 if len(w)==1 else -2]&4)) for w,b in zip(x[2:],bits)),'route labels')
        return grade.ROUTE,qs,bits
    return (None if any(bits) else grade.p.LINEAR),qs,bits


@lru_cache(None)
def graph(raw):
    return dict(model=json.loads(raw),**grade.p.machine(raw)[2])


def rebuild(x,y,weights):
    baseline,q,bits = decode(x,y)
    result = {}
    if baseline:
        answer = dict(engineering=True,pool=[[0,baseline]],graph=graph(wire(baseline)),prefix=digest([x,y]))
        return {a:answer for a in ARMS},{}
    support,stats = membership(q,bits)
    require(stats['count']>0,'impossible tape')
    ties = {}
    for arm in ARMS:
        expected = dict(prefix=digest([x,y]),engineering=False,conditioning=stats)
        if arm=='random':
            rng = Random(18796350)
            values = [rng.randrange(-100000,100001) for _ in range(225)]
        elif arm=='equal':
            values = [0]*225
        else:
            values,expected['forecast'] = infer(weights[arm],NETS[arm][0],q,bits)
        pool,ties[arm],score = select(support,values)
        require(len(pool)==min(stats['count'],8),'slate size')
        for _,(mode,a,d) in pool:
            require(bits==[lesson.answers(a,d,t)[int(mode=='recheck')] for t in q],'incompatible proposal')
        expected.update(pool=pool,weights=digest(values),graph=graph(wire(pool[0][1])),
                        work=meter(support,score,values[-1]))
        result[arm] = expected
    return result,ties


def run(root):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    weights = nets(root)
    base = lesson.stamp(grade.FILES)
    net_hashes = {label:lesson.key(v) for label,v in weights.items()}
    addon = dict(base,**lesson.stamp(EXTRA),learned=net_hashes['live'])
    config = dict(files=dict(addon,**lesson.stamp(FILES)),nets=net_hashes)
    records,checkpoints = [],{}
    log = defaultdict(Counter)
    report = {}
    fees = Counter()
    for b in BUYERS:
        buy,out = [root/t/b for t in ('buy','construct')]
        require(load(buy/'key')==(base if b in ('fixed','entropy') else addon),'acquisition stamp')
        require(load(out/'key')==config,'construction stamp')
        files = {f'{g}-{k}.json' for k in grade.KINDS for g in range(16)}
        for folder in (buy,out):
            require({p.name for p in folder.glob('*.json')}==files,'coverage')
        totals = defaultdict(Counter)
        support = defaultdict(list)
        for g in range(16):
            for k in grade.KINDS:
                f = f'{g}-{k}.json'
                tape = load(buy/f)[0]['tape']
                saved = load(out/f)[0]
                require(set(saved)=={f'{a}-{n}' for a in ARMS for n in (16,32)},'arms')
                for n in (16,32):
                    x,y = tape['x'][:n],tape['y'][:n]
                    require(len(x)==n,'prefix')
                    key = digest([x,y])
                    if key not in checkpoints:
                        checkpoints[key] = rebuild(x,y,weights)
                    candidates,ties = checkpoints[key]
                    for a,entry in candidates.items():
                        label = f'{a}-{n}'
                        recorded = saved[label]
                        require(wire(recorded)==wire(entry),
                                str((b,f,label,[z for z,v in entry.items() if v!=recorded.get(z)])))
                        log['outputs']['graphs'] += 1
                        if entry['engineering']:
                            log['outputs']['bypass'] += 1
                            continue
                        log['outputs']['retained'] += len(entry['pool'])
                        fees.update(entry['work'])
                        log[a]['first'] += ties[a][0]
                        log[a]['cutoff'] += ties[a][1]
                    # Post-selection syntax diagnostic. No reference model enters rebuild.
                    if k in ('latch','recheck'):
                        reference,_ = grade.p.source(g)[k]
                        count = candidates['live'].get('conditioning',{}).get('count',0)
                        support[n].append(count)
                        for a,item in candidates.items():
                            slate = [w for _,w in item['pool']]
                            totals[str(n)+'/selected'][a] += int(slate[0]==reference)
                            totals[str(n)+'/retained'][a] += int(reference in slate)
                records.append((b,f,digest([tape['x'],tape['y']]),digest(saved)))
        limits = {n:dict(min=min(c),max=max(c),within_eight=sum(v<=8 for v in c),
                         bypass=sum(v==0 for v in c)) for n,c in support.items()}
        report[b] = dict(structural_support=limits,syntax=totals)
        print('checked',b,file=sys.stderr,flush=True)
    return dict(files=digest(config),records=digest(records),tapes=len(records),
                distinct_prefixes=len(checkpoints),output=log.pop('outputs'),ties=log,
                ranking_counters=fees,buyers=report)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),separators=(',',':'),sort_keys=True))
