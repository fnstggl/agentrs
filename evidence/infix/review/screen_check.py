"""Independent dictionary counts, acquisition and integer D01 review."""
from collections import Counter
from functools import lru_cache
from itertools import permutations
from math import factorial, prod
from pathlib import Path
from random import Random
import json
import sys
import numpy as np
from infix.review import calibrate
if __package__:
    from . import preflight_check as q
else:
    import preflight_check as q

LAW = ('immediate','priority','pending')
RANKS = tuple(permutations(range(3)))
N = 6**7
ALL = (1<<N)-1
FILES = ('infix/plan.md','infix/screen.md','infix/screen.py','infix/condition.py','infix/host.py',
         'infix/review/calibrate.py','infix/review/prior.py','infix/review/prior.cpp','lab/infix.py',
         'lab/integer_batch.py','lab/graph.py','bookflow/compile.py','rollup/practice.py')
PHASES = ('acquire','16','32')


def fixed():
    r = Random(15996350)
    return [[1]]+[[1,7*k+12] for k in range(21)]+[
        [r.randrange(7)]+[7*r.randrange(21)+7+r.randrange(7) for _ in range(5)] for _ in range(10)]


def tape(words,replies):
    q.require(len(replies)==len(words)<=32,'purchase budget')
    keys = [q.sha([words[:i],replies[:i],w]) for i,w in enumerate(words)]
    tokens = sum(map(len,words))
    return dict(x=words,y=replies,keys=keys,tokens=tokens,buttons=tokens-len(words),
                replies=len(replies),resets=len(replies))


def slots(f):
    return [(name,f[:j].count(name)) for j,name in enumerate(f)]


def reconstruct(style,meaning,rank=0):
    return [style,[name+7*RANKS[rank//6**name%6][idx] for name,idx in slots(meaning)]]


@lru_cache(None)
def tiers(slot):
    """Bit i denotes dictionary i under the lexicographic local permutations."""
    f,j = slot
    unit = 6**f
    ones = (1<<unit)-1
    copies = ALL//((1<<(6*unit))-1)
    return tuple(copies*sum(ones<<(p*unit) for p,row in enumerate(RANKS) if row[j]==level)
                 for level in range(3))


@lru_cache(128)
def edge(outer,inner,pending,right):
    """Labels allowing the given parent-child edge in an ordered binary tree."""
    if inner is None:
        return ALL
    ok = 0
    for i,a in enumerate(tiers(outer)):
        for j,b in enumerate(tiers(inner)):
            if j>i or (j==i and right==(pending and i==0)):
                ok |= a&b
    return ok


def matches(style,positions,word,want):
    """Enumerate parenthesizations. Filter each by all internal edges jointly."""
    ops = [positions[t//7-1] for t in word[1:]]
    @lru_cache(None)
    def trees(i,j):
        if i==j:
            return [(None,word[i]%7,ALL)]
        out = []
        for k in range(i,j):
            top = ops[k]
            for a,u,x in trees(i,k):
                left = x & edge(top,a,style=='pending',False)
                if not left:
                    continue
                for b,v,y in trees(k+1,j):
                    hit = left & y & edge(top,b,style=='pending',True)
                    if hit:
                        out.append((top,q.combine(top[0],u,v),hit))
        return out
    answers = trees(0,len(ops))
    total = good = 0
    for _,rating,bits in answers:
        q.require(not (total&bits),'ambiguous parse support')
        total |= bits
        if rating==want:
            good |= bits
    trees.cache_clear()
    q.require(total==ALL,'incomplete parse support')
    return good


def survivors(style,f,x,y):
    positions = slots(f)
    alive = 1 if style=='immediate' else ALL
    checks = patterns = 0
    for w,z in zip(x,y,strict=True):
        if not alive:
            break
        checks += alive.bit_count()
        if style=='immediate':
            patterns+=1
            if q.reduce_word((style,f),w)!=z:
                alive=0
        else:
            patterns+=3**(len(w)-1)
            alive &= matches(style,positions,w,z)
    bits = np.frombuffer(alive.to_bytes(N//8,'little'),np.uint8)
    ids = np.flatnonzero(np.unpackbits(bits,bitorder='little'))
    return ids,dict(checks=checks,patterns=patterns,hash=q.sha(ids.astype('<i4').tobytes()))


def bank(x,y,n):
    """Rebuild ordered bank and weights. Agreement ranking supplied by the screen."""
    reverse = y[0]==5
    raw = q.coded(y,reverse)
    known = [q.SIGNATURE.index(z) for z in raw[1:n+1]]
    missing = [3-known.count(i) for i in range(7)]
    free = [i for i,c in enumerate(missing) for _ in range(c)]
    q.require(min(missing)>=0 and n+len(free)==21,'letter counts')
    count = factorial(len(free))//prod(map(factorial,missing))
    early = n==15
    rng = np.random.default_rng(16196350 if early else 16296350)
    pool = []
    weights = []
    strata = {}
    for style in LAW:
        if early:
            mass = count*N
            info = dict(checks=0,patterns=0,hash=None)
            for _ in range(512):
                f = known+rng.permutation(free).tolist()
                idx = 0 if style=='immediate' else int(rng.integers(N))
                pool.append(reconstruct(style,f,idx))
            size = 512
        else:
            f = known+free
            ids,info = survivors(style,f,x[1+n:],raw[1+n:])
            mass = len(ids)*(N if style=='immediate' else 1)
            if len(ids)>512:
                ids = rng.choice(ids,512,replace=False)
            size = len(ids)
            pool.extend(reconstruct(style,f,int(idx)) for idx in ids)
        if size:
            q.require((mass*512)%size==0,'integral mass')
            weights.extend([mass*512//size]*size)
        strata[style] = dict(**info,count=mass,represented=size)
    installed = [q.reduce_word(q.OLD,w) for w in x]==raw
    if installed:
        pool.insert(0,q.OLD)
        weights.insert(0,2*factorial(21)*512)
    report = dict(size=len(pool),bank=q.sha([pool,weights]),strata=strata,installed=installed,
                  flag=reverse,profiles=0 if installed else len(pool)*1024,
                  decision='dominant atom' if installed else 'agreement')
    if installed:
        report.update(top=0)
    else:
        report.update(scale=sum(weights)*1024)
    return report,pool,reconstruct('immediate',known+free),sum(weights)//512


def lock_check(lock,x,y,n,decoded,stats):
    q.same(lock['prefix'],q.sha([x,y]),'lock prefix')
    prior = lock['prior']
    check,pool,direct,total = bank(x,y,n)
    q.same({k:prior[k] for k in check},check,'conditional support')
    index = prior['top']
    q.require(type(index) is int and 0<=index<len(pool),'index')
    if not prior['installed']:
        q.require(0<=prior['best']<=prior['scale'],'nomination utility')
    graphs = lock['graphs']
    wanted = dict(start=q.OLD,fixed=direct,conditional=pool[index],native=graphs['native']['model'])
    if decoded is not None:
        wanted['decoded'] = decoded
    q.same({k:v['model'] for k,v in graphs.items()},wanted,'model identity')
    if decoded is not None:
        q.require(sum(v['represented'] for v in check['strata'].values())==1,'unresolved structural ranks')
    native = lock['native']
    q.require(native['complete'] and len(native['strata'])==6,'native scope')
    bystyle = {name:row['count'] for name,row in check['strata'].items()}
    canonical = bystyle['immediate']//N+bystyle['priority']+bystyle['pending']
    q.require(canonical==native['canonical'] and native['total_mass']==total,'native counts')
    expect = {(rev,style):bystyle[style] if rev==check['flag'] else 0
              for rev in (False,True) for style in LAW}
    actual = {(row['reverse'],row['style']):row['count'] for row in native['strata']}
    q.require(actual==expect and all(s['complete'] for s in native['strata']),'label counts')
    full = all(not s['sampled'] for s in native['strata'])
    d = native['count']
    q.require(full==native['full_support'] and (d==canonical if full else 0<d<=canonical)
              and native['paid_checks']==len(x)*(d+1)
              and native['mock_rollouts']==(d*1024 if d>1 else 0),'native billing')
    stats.update(locks=1,unique_behavior=int(canonical==1),all_retained=int(full),
                 supplied_top_indices=int(not prior['installed']),profiles=prior['profiles'],
                 native_rollouts=native['mock_rollouts'])
    stats['max_behavior_count'] = max(stats['max_behavior_count'],canonical)
    stats['min_behavior_count'] = min(stats.get('min_behavior_count',canonical),canonical)


def one(g,k,records,stats):
    raw = records['acquire']
    q.same(raw['lock'],q.sha(raw['early']),'early lock')
    keys,reverse = q.draw(g)
    if k in ('keep','invert'):
        model = q.OLD
        reverse = k=='invert'
    else:
        model = ['immediate' if k=='route' else k,keys]
    tests = q.goals(g)
    base = fixed()
    def ask(w):
        q.verify_word(w,6)
        z = q.reduce_word(model,w)
        return 6-z if reverse else z
    (style,mapping),flag,trace = calibrate.identify(ask,all_keys=False)
    q.require(style==model[0] and flag==reverse,'identification')
    adaptive = trace['x']
    q.require(base[:16]==adaptive[:16] and len(adaptive)==(23 if style=='immediate' else 29),
              'schedule')
    words = base+adaptive+tests
    response = q.coded(q.execute(model,words)[0],reverse)
    truth = response[-128:]
    paths = dict(fixed=(base,response[:32]),active=(adaptive,response[32:-128]))
    q.same(trace['y'],paths['active'][1],'meter')
    lock_check(raw['early'],base[:16],response[:16],15,None,stats['early'])
    for name,(x,y) in paths.items():
        paid = tape(x,y)
        q.same(raw[name]['tape'],paid,'acquisition')
        active = name=='active'
        lock_check(raw[name]['late'],x,y,20 if active else 21,
                   [style,mapping] if active else None,stats[name])
        for key in ('replies','resets','tokens','buttons'):
            stats[name][key]+=paid[key]
    cache = {}
    for phase in ('16','32'):
        scores = {}
        for name,(x,y) in paths.items():
            if phase=='16' and name=='active':
                continue
            limit = min(len(x),int(phase))
            left = 0 if name=='fixed' else 32
            locks = {'early':raw['early']}
            if phase=='32':
                locks['late'] = raw[name]['late']
            for stage,lock in locks.items():
                for arm,frozen in lock['graphs'].items():
                    tag = '-'.join((name,stage,arm))
                    ident = q.sha(frozen['model'])
                    if ident not in cache:
                        cache[ident] = q.execute(frozen['model'],words)
                    z,meta = cache[ident]
                    q.same(frozen,dict(model=frozen['model'],**{m:meta[m] for m in
                            ('nodes','size','cells','sha')}),'compiled graph')
                    rev,loss = q.head(z[left:left+limit],y[:limit])
                    if (stage=='late' or phase=='16') and arm in ('decoded','conditional','native'):
                        q.require(min(loss)==0 and rev==reverse,'inconsistent nominee')
                    pred = q.coded(z[-128:],rev)
                    errors = [abs(a-b) for a,b in zip(pred,truth,strict=True)]
                    scores[tag] = dict(answers=pred,reverse=rev,loss=loss,hits=errors.count(0),
                                       mae_sum=sum(errors),sha=meta['sha'])
                    stats['hits'][phase+'-'+tag][k]+=errors.count(0)
                    stats['totals'].update(deployments=1,goals=len(pred),tied=int(loss[0]==loss[1]))
        q.same(records[phase],dict(commit=q.sha(raw),scores=scores,truth=q.sha(truth)),
               'committed grades')
    stats['totals'].update(devices=1,unique_graphs_per_device=len(cache),
                           evaluation_prefixes=(1+len(cache))*sum(map(len,words)))


def run(root):
    key = {f:q.sha((q.ROOT/f).read_bytes()) for f in FILES}
    stats = {name:Counter() for name in ('early','fixed','active','totals')}
    from collections import defaultdict
    stats['hits'] = defaultdict(Counter)
    stats['code'] = q.sha(key)
    for phase in PHASES:
        q.same(json.loads((root/phase/'key').read_bytes()),key,'source stamp')
    stamps = []
    elapsed = {p:Counter() for p in PHASES}
    for g in range(16):
        for k in q.KINDS:
            records = {}
            for phase in PHASES:
                data = (root/phase/f'{g}-{k}.json').read_bytes()
                stamps.append(q.sha(data))
                records[phase],bill = json.loads(data)
                a,b = bill['total']
                q.require(0<=a<float('inf') and 0<=b<float('inf') and bill['peak']>0,'billing')
                elapsed[phase].update(cpu=a,wall=b)
                elapsed[phase]['peak'] = max(elapsed[phase]['peak'],bill['peak'])
            one(g,k,records,stats)
    stats['input_digest'] = q.sha(stamps)
    stats['recorded_times'] = {p:{k:round(v,6) for k,v in rec.items()} for p,rec in elapsed.items()}
    return stats


if __name__=='__main__':
    print(q.encode(run(Path(sys.argv[1]) if len(sys.argv)>1 else q.ROOT/'infix/.cache')).decode())
