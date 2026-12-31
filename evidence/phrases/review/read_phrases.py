"""Inspect D01 structure, replay each physical deployment and the fixed-price frontier."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
from math import isfinite
from pathlib import Path
from random import Random
import gzip
import json
import sys
import numpy as np
from joints.review.integer_read import Interpreter
if __package__:
    from . import phrase_bounds as b, row_alias as alias
    from .phrase_limits import OPEN, pairs_word
else:
    import phrase_bounds as b, row_alias as alias
    from phrase_limits import OPEN, pairs_word

SEQ = [(g,k) for g in range(438800,438808) for k in b.ABCDE]
BUYERS = ('uniform','tour','isolate','resolve','rival')
BANKS = ('random','single','group','deep')
GROUPS = ('base','library',*BANKS,'rival')
LABELS = ('hits','iid','subset','whole','final','paid_wrong','head_floor','policy','exact','service')
raw = alias.raw


def require(test, label):
    if not test:
        raise ValueError(label)


def digest(binary):
    return sha256(binary).hexdigest()


def sig(d):
    return digest(raw(d))


def load(root, name, locks):
    path = root/(name+'.json.gz')
    stream = path.read_bytes()
    locks[path.name] = digest(stream)
    rows = json.loads(gzip.decompress(stream))
    require([(v['g'],v['k']) for v in rows] == SEQ, ('membership',name))
    return rows


def allowed(c, budget=5):
    require(set(c) == {'cpu','wall','kib'} and all(isfinite(z) and z >= 0 for z in c.values())
            and c['kib'] > 0, 'resource data')
    return c['cpu'] <= budget and c['kib'] <= 512*1024


def charge(a, b):
    allowed(a)
    allowed(b)
    return dict(cpu=a['cpu']+b['cpu'], wall=a['wall']+b['wall'], kib=max(a['kib'],b['kib']))


def recover(text):
    """Parse the exact byte family, including both directional lookups and total delays."""
    body = json.loads(text)
    nodes = body['nodes']
    require(raw(body) == text.encode() and set(body)=={'nodes','initial','out'}
            and body['out']==len(nodes)-1, 'canonical graph')
    count = len(nodes)
    if count in (2,5,6):
        require(body['initial']==[] and nodes[0]==['input'], 'static state')
        if count==2:
            require(nodes[1]==['constant',4], 'Line')
            return dict(kind='line')
        glyph = nodes[1][1]
        key = [['input'],['constant',glyph],['compare',0,1]]
        for value in (3,4):
            if value != glyph:
                key.append(['constant',value])
        key.append(['select',2,key.index(['constant',3]),key.index(['constant',4])])
        require(glyph in b.GLYPHS and nodes==key,'Key')
        return dict(kind='key',glyph=glyph)
    require(count in (32,40) and body['initial']==[0]*5, 'recurrent shape')
    lut = nodes[5][2]
    require(len(lut)==625 and set(lut)<={0,1} and not any(lut[::25]+lut[:25]), 'permissions')
    fixed = [['input'],['read',0],['write',0,0],['affine',1,25,0],['combine',3,0],
             ['gather',4,lut],['write',1,5],['read',1],['affine',0,25,0],['combine',8,1],
             ['gather',9,lut],['combine',7,10],['constant',2],['compare',11,12],
             ['read',2],['read',3],['read',4],['constant',1],['compare',5,17],
             ['constant',5],['combine',15,19],['constant',4],['combine',14,21]]
    if count==40:
        delta = list(range(-192,0))+[0]*193
        tail = [['affine',22,-1,192],['combine',20,23],['gather',24,delta],['combine',22,25],
                ['select',18,26,22],['constant',8],['combine',16,28],['affine',27,-1,192],
                ['combine',29,30],['gather',31,delta],['combine',27,32],['select',13,33,27]]
    else:
        tail = [['select',18,20,22],['constant',8],['combine',16,24],['select',13,25,23]]
    h = count-6
    tail += [['write',2,h],['write',3,14],['write',4,15],['affine',14,-1,0],['combine',h,h+4]]
    require(raw(fixed+tail)==raw(nodes), 'wiring or policy')
    return dict(kind='optimal' if count==40 else 'suffix',
                matrix=[lut[25*i+1:25*(i+1)] for i in b.GLYPHS])


def as_spec(env):
    law, item, _ = env
    if law == 'line':
        return dict(kind=law)
    if law == 'key':
        return dict(kind=law,glyph=item)
    return dict(kind=law,matrix=[[int(j in item[i]) for j in b.GLYPHS] for i in b.GLYPHS])


def predict(s, x):
    if s['kind'] in ('line','key'):
        return 4-(np.asarray(x)==s.get('glyph',-1))
    lut = np.zeros((1,25,25),bool)
    lut[0,1:,1:] = s['matrix']
    return alias.fast(s['kind'],lut,x).reshape(len(x),-1)


def run(text, stream):
    spec = recover(text)
    vm = Interpreter(text)
    slots = list(vm.initial)
    results = []
    for block in stream.T:
        slots,value = vm.step(block, slots)
        results.append(np.broadcast_to(value,block.shape))
    z = np.array(results,dtype=np.int16).T
    require(np.array_equal(predict(spec, stream),z), 'physical replay')
    return spec,z,vm.cost


def code(z):
    return digest(np.ascontiguousarray(z,dtype=np.int8).tobytes())


def grades(train, z, y, target, ok):
    po = int((train==y).sum())
    neg = int((-train==y).sum())
    sign = 1 if po>=neg else -1
    require(sign*int(y[0,0]) == 4 and min(po,neg)==0, 'sign witness')
    prediction = sign*z
    ok_mask = (prediction==target) & ok
    pairs = np.zeros((4,4),np.int32)
    np.add.at(pairs,(z.ravel()-1,np.abs(target).ravel()-1),1)
    total = int(ok_mask.sum())
    return dict(ok=ok,head=sign,hits=total,q=total/5632,iid=int(ok_mask[:64].sum()),
                subset=int(ok_mask[64:].sum()),whole=int(ok_mask.all(1).sum()),
                final=int(np.sum((prediction.sum(1)==target.sum(1)) & ok)),
                inverse=int(np.sum((-prediction==target) & ok)),paid_wrong=train.size-max(po,neg),
                head_floor=5632-int(pairs.max(1).sum()),confusion=pairs.tolist(),
                raw=code(z),training=code(train),prediction=code(prediction))


def fixed_words(buyer):
    if buyer=='uniform':
        rng = Random(441105)
        return OPEN+[[rng.choice(b.GLYPHS) for _ in range(28)] for _ in range(30)]
    if buyer=='isolate':
        pairs = list(product(b.GLYPHS,repeat=2))
        Random(441107).shuffle(pairs)
        return OPEN+[pairs_word(pairs[i:i+9]) for i in range(0,270,9)]
    if buyer=='tour':
        rng = Random(441106)
        edges = {i:b.GLYPHS.copy() for i in b.GLYPHS}
        for links in edges.values():
            rng.shuffle(links)
        stack = [1]
        order = []
        while stack:
            tail = edges[stack[-1]]
            if tail:
                stack.append(tail.pop())
            else:
                order.append(stack.pop())
        cycle = order[:0:-1]
        return OPEN+[[cycle[(27*j+i)%576] for i in range(28)] for j in range(30)]


def purchased(t, again, buyer, env):
    x,y = t['x'], t['y']
    require(x[:2]==OPEN and len(x)==len(y)==len(t['log'])==32, 'length')
    require(all(len(w)==28 and all(type(a) is int and 0<=a<=24 for a in w) for w in x), 'symbols')
    designed = fixed_words(buyer)
    require(designed is None or designed==x,'fixed orders')
    require([b.quote(env,w) for w in x]==y,'measurement')
    require(t['sha']==sig([x,y])==again['sha'] and again['actions']==0, 'purchase identity')
    require(t['prices']=={str(n):b.price(n) for n in (16,32)}, 'action charge')
    require(again['replay']==sig({k:t[k] for k in ('x','y','sha','prices','log')}), 'repeat')
    for j,v in enumerate(t['log']):
        require(v['before']==sig([x[:j],y[:j],x[j],v['work']]), 'before reply')
    allowed(again['cost'],10)
    return allowed(t['cost'],10)


def library(x,y,log):
    expected = [dict(kind='line')]+[dict(kind='key',glyph=i) for i in b.GLYPHS]
    maps = [lambda i,j:True,lambda i,j:False,lambda i,j:i%2==j%2,
            lambda i,j:i//12==j//12,lambda i,j:(j-i)%24<12]
    for relation in maps:
        m = [[int(relation(i,j)) for j in range(24)] for i in range(24)]
        expected.extend(dict(kind=rule, matrix=m) for rule in ('optimal','suffix'))
    losses = [int((predict(s,x)!=np.abs(y)).sum()) for s in expected]
    j = losses.index(min(losses))
    require(losses==log['paid'] and log['pick']==j,'library ranking')
    return expected[j]


def frontier(row, goal, env):
    x,y = row['x'],row['y']
    require([b.quote(env,w) for w in x]==y and row['sha']==sig([x,y]),'demonstration')
    pairs = list(product(b.GLYPHS,repeat=2))
    expected = OPEN+[pairs_word(pairs[i:i+9]) for i in range(0,576,9)]
    s = env[2]
    relation = {i:set() for i in b.GLYPHS}
    key = set()
    for j,(a,d) in enumerate(pairs):
        u,l = divmod(j,9)
        if y[2+u][l*3] == s*3:
            key.add(a)
        if y[2+u][l*3+1] == s:
            relation[a].add(d)
    w = b.policy_word(relation) if any(relation.values()) else [0]*4
    require(x==expected+[w+[0]*24] and row['clones']==[32,32,3] and row['prices']==b.price(67), 'frontier price')
    fit = ('optimal' if s*sum(y[-1][:4])==10 else 'suffix',relation,s) if any(w) else (
            ('key',next(iter(key)),s) if key else ('line',None,s))
    require(fit==env and row['artifact']==digest(row['raw'].encode()), 'reconstructed')
    stream = np.asarray([w+[0]*16 for w in x]+goal['x'])
    spec,z,_ = run(row['raw'],stream)
    require(spec==row['spec']==as_spec(fit), 'excess graph')
    require(grades(z[:67,:28],z[67:],np.array(y),np.array(goal['y']),True)==row['score'], 'excess score')
    for c in row['costs'].values():
        allowed(c)


def reference(root,locks):
    goals = load(root,'goals',locks)
    front = load(root,'frontier',locks)
    envs = []
    for (g,k),m,row in zip(SEQ,goals,front):
        matrix,key,sign,_ = b.fixture(g)
        env = b.rules(matrix,key,sign)[b.ABCDE.index(k)]
        require(m['x']==list(b.goals(g)) and m['y']==[b.quote(env,w) for w in m['x']], 'fresh goals')
        allowed(m['cost'])
        frontier(row,m,env)
        envs.append(env)
    return goals,envs


def verify_release(rep, stage):
    require(rep['sha']==stage['sha'] and rep['actions']==0 and rep['path']==sig(stage['log'])
            and rep['released']=={m:d['sha'] for m,d in stage['arms'].items()}, 'release replay')
    allowed(rep['cost'])


def from_codes(item):
    law,loss,enc = item
    require(law in (0,1) and type(loss) is int and loss>=0 and len(enc)==144, 'bank record')
    row = [int(enc[i:i+6],16) for i in range(0,len(enc),6)]
    require(all(q.bit_count()==12 for q in row), 'candidate sizes')
    return dict(kind='optimal' if law else 'suffix',matrix=[[(q>>j)&1 for j in range(24)] for q in row])


def choice(a, stage, x, y, n, log):
    model = a['spec']
    if stage=='library':
        require(model==library(x,y,log), 'fixed library')
    elif stage=='rival':
        require(log['paid_miss']==int((predict(model,x)!=np.abs(y)).sum()), 'rival paid score')
    elif stage in BANKS:
        if 'control' in log:
            require(model==log['control'] and model['kind'] in ('line','key') and
                    np.array_equal(predict(model,x),np.abs(y)), 'exact control')
        else:
            idx = log[n]
            require(from_codes(log['bank'][idx]) == model, 'selected model')


def history(t, again, data, repeats, grade, goal, env, buyer, summary, columns, prices):
    ok_buy = purchased(t,again,buyer,env)
    x, y = t['x'], np.asarray(t['y'], int)
    physical = np.asarray([w+[0]*16 for w in x]+goal['x'])
    target = np.asarray(goal['y'], int)
    require(t['sha']==grade['sha'],'graded purchases')
    prices['buyer_cpu'] += t['cost']['cpu']
    prices['buyer_max'] = max(prices['buyer_max'],t['cost']['cpu'])
    prices['replay_cpu'] += again['cost']['cpu']
    summary['orders'] += len(x)
    summary['actions'] += t['prices']['32']['actions']
    for method,record in repeats.items():
        verify_release(record,data[method])
        prices['audit_cpu'] += record['cost']['cpu']
    programs = {}
    oracle = as_spec(env)
    names = set()
    for stage,d in data.items():
        require(d['sha']==t['sha'], 'arm evidence')
        expected = ['line','oracle'] if stage=='base' else (
            [stage,stage+'-first'] if stage in BANKS else [stage])
        suffixes = ('',) if stage=='base' else ('','-cold')
        require(set(d['arms'])=={v+s for v in expected for s in suffixes}, 'methods')
        require(set(d['log']) == (set() if stage=='base' else {'16','32'}), 'fit logs')
        for suffix in suffixes:
            cold = bool(suffix)
            cap = 32 if cold else 16
            if stage != 'base':
                meta = d['log'][str(cap)]
                require(meta['prefix']==sig([x[:cap],t['y'][:cap]]), 'fit prefix')
                fit = d['arms'][stage+suffix]['fit']
                prices['fit_cpu_once'] += fit['cpu']
                summary['fit_calls'] += 1
            for label in expected:
                m = label+suffix
                names.add(m)
                a = d['arms'][m]
                if stage == 'base':
                    prices['base_cpu'] += a['cost']['cpu']
                    require(a['spec']==(oracle if m=='oracle' else dict(kind='line')), 'fixed control')
                else:
                    require(fit==a['fit'] and charge(fit,a['emission'])==a['cost'],'export cost')
                    prices['emission_cpu'] += a['emission']['cpu']
                    choice(a,stage,x[:cap],y[:cap],'pick' if label==stage else 'first',meta)
                ok = allowed(a['cost']) and ok_buy
                prices['fit_max'] = max(prices['fit_max'],a['cost']['cpu'])
                prices['max_kib'] = max(prices['max_kib'],a['cost']['kib'],t['cost']['kib'])
                lock = digest(a['raw'].encode())
                require(lock==a['sha'],'sha')
                if lock not in programs:
                    programs[lock] = run(a['raw'],physical)
                model, out, price = programs[lock]
                require(raw(model)==raw(a['spec']),'decoded model')
                for field,key in [('nodes','nodes'),('cells','cells'),('units','charge')]:
                    require(a[field]==price[key],'resource '+field)
                    summary['max_'+field] = max(summary['max_'+field],a[field])
                summary['programs'] += 1
                wrong = None
                if 'matrix' in model and 'matrix' in oracle:
                    wrong = sum(p!=q for arow,brow in zip(model['matrix'],oracle['matrix'])
                                for p,q in zip(arow,brow))
                records = grade['arms'][m]
                require(set(records)==({'32'} if cold else {'16','32'}),'head budgets')
                identities = set()
                for budget,line in records.items():
                    n = int(budget)
                    calculated = grades(out[:n,:28],out[32:],y[:n],target,ok)
                    calculated.update(wrong=wrong,policy=model['kind']==oracle['kind'],artifact=lock,
                                      exact=model==oracle)
                    require(raw(calculated)==raw({k:v for k,v in line.items() if k!='cost'}),
                            ('grade',buyer,t['g'],t['k'],m,n))
                    allowed(line['cost'])
                    prices['judge_cpu'] += line['cost']['cpu']
                    identities.add((line['head'],line['prediction'],line['artifact']))
                    summary['grades'] += 1
                    summary['excess'] += int(not ok)
                    summary['inverse'] += line['inverse']
                    tag = m if cold else m+'-'+budget
                    aggregate = columns[t['k']].setdefault(tag,[0]*len(LABELS))
                    for i,field in enumerate(LABELS):
                        aggregate[i] += int(line['q']>=.95 if field=='service' else line[field])
                require(len(identities)==1,'frozen identity')
    require(len(names)==22 and names==grade['arms'].keys(),'all grades')
    require(programs.keys()==grade['execution'].keys(),'execution set')
    for c in grade['execution'].values():
        allowed(c)
        prices['execution_cpu'] += c['cpu']
    summary['vm_runs'] += len(programs)


def audit(root,buyers):
    locks = {}
    goals,envs = reference(root,locks)
    counts = Counter()
    report = {}
    for buyer in buyers:
        rows = {v:load(root,v+'-'+buyer,locks) for v in ('tapes','repeat','grade',*GROUPS)}
        reps = {m:load(root,'again-'+m+'-'+buyer,locks) for m in
                (('group','rival') if buyer=='rival' else ('group',))}
        columns = defaultdict(dict)
        costs = Counter()
        for j in range(len(SEQ)):
            history(rows['tapes'][j],rows['repeat'][j],{s:rows[s][j] for s in GROUPS},
                {s:v[j] for s,v in reps.items()},rows['grade'][j],goals[j],envs[j],buyer,
                counts,columns,costs)
        report[buyer] = dict(charges=costs,by_law=columns)
    return dict(inputs=locks,counts=counts,frontier=dict(cases=len(goals),prices=b.price(67)),
                columns=LABELS,results=report)


if __name__ == '__main__':
    print(raw(audit(Path('phrases'),sys.argv[1:] or BUYERS)).decode())
