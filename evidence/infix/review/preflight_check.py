"""Independent precedence reductions and packed D01 replay for anonymous formulas."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import sys
import numpy as np
from lab.infix import build

ROOT = Path(sys.modules[build.__module__].__file__).resolve().parents[1]
KINDS = ('keep','invert','route','priority','pending')
OLD = ['immediate',list(range(21))]
OPEN = [[1],[1,12]]
SIGNATURE = [1,5,6,0,4,3,2]
FILES = ('infix/host.py','infix/plan.md','infix/preflight.md','infix/preflight.py',
         'lab/infix.py','lab/integer_batch.py','lab/graph.py','bookflow/compile.py')


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def encode(x):
    return json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':')).encode()


def sha(x):
    return sha256(x if type(x) is bytes else encode(x)).hexdigest()


def same(x,y,reason):
    require(encode(x)==encode(y),reason)


def draw(g):
    r = Random(15796350+g)
    source = list(range(21))
    keys = []
    while source:
        k = r.randrange(len(source))
        keys.append(source[k])
        source[k] = source[-1]
        source.pop()
    return keys,bool(r.randrange(2))


def goals(g):
    r = Random(15896350+g)
    return [[r.randrange(7)]+[7+7*r.randrange(21)+r.randrange(7) for _ in range(n)]
            for n in (6,7,9,12) for _ in range(32)]


def combine(k,u,w):
    if k==0:
        return min(u,w)
    if k==1:
        return max(u,w)
    if k==2:
        return min(u+w,6)
    if k==3:
        return max(u-w,0)
    if k==4:
        return abs(u-w)
    if k==5:
        return (u+w)//2
    require(k==6,'operation')
    return 6-abs(u-w)


def reduce_word(model,word):
    """Repeatedly remove one operator at the strongest remaining level."""
    kind,keys = model
    scores = [t%7 for t in word]
    operations = [keys[(t-7)//7] for t in word[1:]]
    while operations:
        j = 0
        if kind!='immediate':
            tiers = [op//7 for op in operations]
            high = max(tiers)
            j = len(operations)-1 if high==0 and kind=='pending' else tiers.index(high)
        f = operations.pop(j)%7
        scores[j:j+2] = [combine(f,scores[j],scores[j+1])]
    return scores[0]


def verify_word(word,limit=13):
    require(type(word) is list and 1<=len(word)<=limit and type(word[0]) is int and
            0<=word[0]<7 and all(type(t) is int and 7<=t<=153 for t in word[1:]),'word framing')


def graph(model):
    require(model[0] in ('immediate','priority','pending') and
            sorted(model[1])==list(range(21)),'public dictionary')
    raw = build(model).dump().encode()
    body = json.loads(raw)
    tables = sum(len(node[-1]) for node in body['nodes'] if node[0]=='gather')
    meta = dict(nodes=len(body['nodes']),cells=len(body['initial']),size=len(raw),
                tables=tables,sha=sha(raw))
    require(meta['nodes']<=256 and meta['cells']<=32 and meta['nodes']+tables<=65536,
            'machine budget')
    return body,meta


def machine(body,words):
    """Execute ragged batches in decreasing length order. No padding tokens."""
    order = sorted(range(len(words)),key=lambda i:-len(words[i]))
    traces = [[] for _ in words]
    state = np.tile(body['initial'],(len(order),1))
    ops = body['nodes']
    registers = np.empty((len(ops),len(order)),dtype=np.int64)
    lookup = {j:np.array(n[-1]) for j,n in enumerate(ops) if n[0]=='gather'}
    for position in range(len(words[order[0]])):
        while len(words[order[-1]])<=position:
            order.pop()
        m = len(order)
        cell = state[:m]
        row = registers[:,:m]
        store = {}
        for i,(op,*a) in enumerate(ops):
            if op=='input':
                result = [words[j][position] for j in order]
            elif op=='constant':
                result = a[0]
            elif op=='read':
                result = cell[:,a[0]]
            elif op=='write':
                require(a[0] not in store,'cell conflict')
                store[a[0]] = a[1]
                continue
            elif op=='gather':
                idx = row[a[0]]
                require(idx.min()>=0 and idx.max()<len(lookup[i]),'lookup bounds')
                result = lookup[i][idx]
            elif op=='select':
                result = np.where(row[a[0]],row[a[1]],row[a[2]])
            elif op=='compare':
                result = row[a[0]]==row[a[1]]
            elif op=='combine':
                result = row[a[0]]+row[a[1]]
            elif op=='affine':
                result = row[a[0]]*a[1]+a[2]
            else:
                raise ValueError('unexpected instruction '+op)
            if op in ('combine','affine'):
                require(result.min()>=-2**31 and result.max()<2**31,'overflow')
            row[i] = result
        for c,j in store.items():
            cell[:,c] = row[j]
        answer = row[body['out']]
        require(answer.min()>=0 and answer.max()<7,'rating range')
        if len(body['initial'])==1:
            require(np.array_equal(cell[:,0],answer),'installed register')
        for j,r in zip(order,answer.tolist(),strict=True):
            traces[j].append(r)
    return traces


def execute(model,words):
    for word in words:
        verify_word(word)
    body,meta = graph(model)
    traces = machine(body,words)
    for a,actual in zip(words,traces,strict=True):
        expected = [reduce_word(model,a[:n+1]) for n in range(len(a))]
        same(actual,expected,'prefix evaluation')
    return [a[-1] for a in traces],meta


def coded(r,reverse):
    return [6-z for z in r] if reverse else r.copy()


def head(values,y):
    error = [sum(abs(a-b) for a,b in zip(coded(values,k),y,strict=True)) for k in (False,True)]
    return error[1]<error[0],error


def keycode(key,value):
    return (key+1)*7+value


def probes(table):
    low,high,minus = [table.index(j) for j in (0,15,3)]
    left = [1,keycode(low,2)]
    prefix = [4,keycode(minus,3)]
    return OPEN+[left,left+[keycode(high,6)],[1,keycode(high,6)],
                 prefix,prefix+[keycode(minus,2)],[1,keycode(minus,2)]]


def collision(values,replies):
    for i,u in enumerate(values):
        for j in range(i+1,len(values)):
            if u==values[j] and replies[i]!=replies[j]:
                return [i,j,u]
    return None


def receipt(words,values,old,reverse):
    for w in words:
        verify_word(w,6)
    require(len(words)<=32 and words[:2]==OPEN,'commissioning')
    y = coded(values,reverse)
    flag,loss = head(values,y)
    prior,err = head(old,y)
    require(flag==reverse and loss[int(flag)]==0 and loss[int(not flag)]>0,'orientation')
    size = sum(len(w) for w in words)
    return dict(x=words,y=y,keys=[sha([words[:j],y[:j],w]) for j,w in enumerate(words)],
                tokens=size,buttons=size-len(words),replies=len(words),resets=len(words),
                errors=loss,installed=err,old_flag=prior)


def case(model,rev,q,stats):
    style,table = model
    structural = style!='immediate'
    first = probes(table) if structural else OPEN
    tests = [first]
    if structural:
        a = [reduce_word(model,w) for w in first]
        equal_expected = [1,1,6,1,3 if style=='pending' else 0,0]
        same(a[2:],equal_expected,'display collision')
        if collision([reduce_word(OLD,w) for w in first],a) is None:
            j = next(j for j,t in enumerate(table) if t%7!=j%7)
            tests.append(OPEN+[[1,keycode(j,5)],[SIGNATURE[j%7]]])
    isolate = [[1,keycode(j,5)] for j in range(21)]
    words = [w for block in tests for w in block]+isolate+q
    results,metadata = execute(model,words)
    installed,_ = execute(OLD,words)
    witness = None
    purchases = []
    cursor = 0
    for batch in tests:
        interval = slice(cursor,cursor+len(batch))
        cursor += len(batch)
        record = receipt(batch,results[interval],installed[interval],rev)
        if structural:
            witness = collision(installed[interval],record['y'])
        purchases.append(record)
        for field in ('tokens','replies','buttons','resets'):
            stats[field] += record[field]
        stats['old_ties'] += int(record['installed'][0]==record['installed'][1])
    if structural:
        require(witness is not None,'installed collision')
        stats['collisions'] += 1
        stats['opening_collision'] += int(witness[:2]==[0,1])
    individual = results[cursor:cursor+21]
    same(individual,[SIGNATURE[x%7] for x in table],'single key meanings')
    target = coded(results[-128:],rev)
    old = installed[-128:]
    answers = [coded(old,reverse) for reverse in (False,purchases[0]['old_flag'])]
    baseline,orient = [sum(a==b for a,b in zip(pred,target,strict=True)) for pred in answers]
    wrong = sum((z+1)%7==z for z in target)
    stats.update(installed=baseline,refitted=orient,goals=len(q),isolated=21,
                 prefixes_each=sum(map(len,words)),extra_clones=len(tests)-1,offset_hits=wrong)
    for field in ('nodes','tables','size','cells'):
        stats['max_'+field] = max(stats['max_'+field],metadata[field])
    stats['max_charge'] = max(stats['max_charge'],metadata['nodes']+metadata['tables'])
    return dict(metadata,tests=purchases,witness=witness,isolated=individual,installed=baseline,
                refit=orient,targets=sha(target),wrong=wrong)


def run(path):
    data = json.loads(path.read_bytes())
    require(set(data)=={'key',*(f'{j}.json' for j in range(16))},'group coverage')
    same(data['key'],{name:sha((ROOT/name).read_bytes()) for name in FILES},'source keys')
    stats = {k:Counter() for k in KINDS}
    elapsed,wall,peak = 0.,0.,0
    for g in range(16):
        raw,bill = data[f'{g}.json']
        table,rev = draw(g)
        q = goals(g)
        found = {}
        for k in KINDS:
            model = OLD if k in KINDS[:2] else ['immediate' if k=='route' else k,table]
            reverse = k=='invert' if k in KINDS[:2] else rev
            found[k] = case(model,reverse,q,stats[k])
        same(found,raw,'case records '+str(g))
        a,b = [found[k]['tests'][0] for k in KINDS[3:]]
        require(a['x']==b['x'] and [j for j,(x,y) in enumerate(zip(a['y'],b['y'])) if x!=y]==[6],
                'twin difference')
        cpu,clock = bill['elapsed']
        require(0<=cpu<float('inf') and 0<=clock<float('inf') and type(bill['peak']) is int
                and bill['peak']>0,'timing')
        elapsed += cpu
        wall += clock
        peak = max(peak,bill['peak'])
    totals = {key:sum(z[key] for z in stats.values()) for key in
              ('tokens','buttons','replies','resets','goals','isolated','prefixes_each','extra_clones')}
    return dict(commitment=sha(data),by_kind=stats,total=totals,recorded_cpu=round(elapsed,6),
                recorded_wall=round(wall,6),peak_kib=peak)


if __name__=='__main__':
    path = Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'infix/visibility.json'
    print(encode(run(path)).decode())
