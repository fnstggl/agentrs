"""Internal development audit. No learner, search, scoring or host imports."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import base64
import json
import lzma

import numpy as np

from morphism.review import reader as r
from morphism.public_filter import restrict  # shared rival, outside independent claims
if __package__:
    from .panel_buyer import compatible,historical,plain,TAPES,witness
else:
    from panel_buyer import compatible,historical,plain,TAPES,witness


EDIT = ('cold','wide','reverse','edges','random','greedy','immediate','shuffle',
        'zero','hundred','thousand')
CONVENTIONAL = ('library','witness','broad','first','filtered','filtered_first')
LATER = ('reopen','repeat','suppress')
FIXED = set(('live','identity','start','cut','sham','restore','buyer','reference'))
SIXTEEN = FIXED | set(EDIT+CONVENTIONAL)
THIRTY_TWO = SIXTEEN | set(LATER) | {a+'32' for a in EDIT+CONVENTIONAL}
BILLS = {'live',*LATER} | {k+s for s in ('','32') for k in EDIT+('library','witness','enumerate')}
check = r.check


def group(h):
    raw = lzma.decompress(base64.b64decode(Path(f'morphism/panel-{h}.xz.b64').read_bytes()))
    rows = list(map(json.loads,raw.splitlines()))
    check([(x['group'],x['case'],x['kind']) for x in rows]==
          [(h,i,k) for i in range(16) for k in r.KINDS],'panel allocation')
    return rows,sha256(raw).hexdigest()


def apply(base,events,buyer=False):
    g,y = [u[:] for u in base['graph']],base['labels'][:]
    old = len(g)
    touched = set()
    for token in events:
        op,s,a,*fields,end = token
        check(all(type(x) is int for x in [s,a,*fields]) and end=='end','opcode')
        check(0<=s<len(g) and 0<=a<4 and (s,a) not in touched,'binding')
        touched.add((s,a))
        if op=='state':
            check(len(g)==old and len(fields)==5 and 0<=fields[0]<4 and
                  all(0<=u<=old for u in fields[1:]),'state')
            if not buyer:
                check((fields[1:],fields[0]) in zip(g,y),'copy')
            g.append(fields[1:])
            y.append(fields[0])
            v = old
        else:
            check(op=='edge' and len(fields)==1 and 0<=fields[0]<len(g),'edge')
            v = fields[0]
        check(g[s][a]!=v,'unchanged token')
        g[s][a] = v
    return g,y


def controls(base,events,graphs):
    g,_ = apply(base,events)
    for name in ('live','identity','restore'):
        check(g==graphs[name],name)
    cut = [v[:] for v in g]
    if events:
        _,s,a,*_ = events[0]
        cut[s][a] = base['graph'][s][a]
        check(cut!=g,'cut not applied')
    check(cut==graphs['cut'],'cut')
    def rename(v):
        return {1:2,2:1}.get(v,v)
    check(all([rename(j) for j in u]==graphs['sham'][rename(i)] for i,u in enumerate(g))
          and len(graphs['sham'])==len(g),'sham')


def d01(graph,lamps):
    # Reconstruct archived digest preimages and execute the fixed instruction set.
    nodes = [['read',0],['input'],['affine',0,4,0],['combine',2,1],
             ['gather',3,sum(graph,[])],['write',0,4],['gather',0,lamps]]
    raw = json.dumps(dict(initial=[0],nodes=nodes,out=6),separators=(',',':'),sort_keys=True).encode()
    p = json.loads(raw)
    def run(s,a):
        regs = []
        future = None
        for op,*args in p['nodes']:
            if op=='read':
                v = s
            elif op=='input':
                v = a
            elif op=='affine':
                v = regs[args[0]]*args[1]+args[2]
            elif op=='combine':
                v = regs[args[0]]+regs[args[1]]
            elif op=='gather':
                v = args[1][regs[args[0]]]
            elif op=='write':
                future = regs[args[1]]
                v = None
            else:
                raise ValueError('instruction')
            regs.append(v)
        return future,regs[p['out']]
    for i in range(len(graph)):
        for a in range(4):
            check(run(i,a)==(graph[i][a],lamps[i]),'load')
    return sha256(raw).hexdigest(),len(raw)


def fitted(graph,paid,target):
    check(6<=len(graph)<=9 and all(len(u)==4 and all(type(v) is int and
          0<=v<len(graph) for v in u) for u in graph),'graph')
    counts = [[0]*4 for _ in graph]
    for w,y in paid:
        for s,v in zip(r.path(graph,w),y,strict=True):
            counts[s][v] += 1
    labels = [c.index(max(c)) for c in counts]
    mask = [sum(c)>0 for c in counts]
    code,size = d01(graph,labels)
    g,y = target['graph'],target['labels']
    row = dict(hash=r.sha(graph),labels=labels,vm=code,size=size,
               correct=r.hits(graph,labels,g,y),exact=r.split(graph,labels,g,y) is None)
    return row,mask


def check_grades(graphs,paid,target,record,n):
    expected = SIXTEEN if n==16 else THIRTY_TWO
    check(set(record)==expected,'arm coverage')
    cached = {}
    masks = {}
    for name in sorted(expected):
        g = graphs[name]
        code = r.sha(g)
        if code not in cached:
            cached[code] = fitted(g,paid,target)
        grade,masks[name] = cached[code]
        check(r.sha(record[name])==r.sha(grade),'D01 grades '+name)
    sham,live = record['sham'],record['live']
    check(r.split(graphs['sham'],sham['labels'],graphs['live'],live['labels']) is None,'sham semantics')
    return masks


def editor(base,rows,memory,record,graph,width=8):
    check(record['rows']==r.sha(rows),'evidence')
    check(record['previous']==r.sha(memory),'restart')
    check(record['compatible']==compatible(base,rows),'shortcut')
    selected = record['selected']
    g,y = apply(base,selected)
    check(g==graph and len(selected)<=3,'selection')
    loss = sum(a!=b for w,z in rows for a,b in zip(r.observe(g,y,w),z,strict=True))
    check(record['best']==(0 if record['compatible'] else loss),'empirical loss')
    check(len(record['memory'])<width,'memory count')
    for program in record['memory']:
        check(0<len(program)<=3,'history length')
        apply(base,program)
    if record['compatible']:
        check(not selected and not record['memory'] and record['tested']==0,'shortcut edit')
    step = sum(len(w) for w,z in rows)
    if not record['compatible']:
        step += len(rows)*max(len(w) for w,y in rows)*(record['tested']+1+len(memory))
    check(record['steps']==step and 0<=record['rejected']<=record['tested'],'advances')
    if 'levels' in record:
        check(len(record['levels'])<=3,'depth')
        check(record['tested']==sum(level['n'] for level in record['levels']),'proposals')
        kept = sum(len(level['selected']) for level in record['levels'])
        check(kept+record['rejected']==record['tested'],'rejections')


def trajectory(row):
    base,paid,graphs,bills = (row[k] for k in ('base','paid','graphs','bills'))
    check(len(row['path'])==5 and row['audit']['digest']==r.sha(row['path']),'identity digest')
    memory = []
    for n,entry in zip(range(8,17,2),row['path'],strict=True):
        g = entry['graph']
        editor(base,paid[:n],memory,entry,g)
        memory = entry['memory']
        if n<16:
            labels = r.refit(g,paid[:n])
            check(entry['forecasts']==[r.observe(g,labels,w) for w,y in paid[n:n+2]],'forecast')
        else:
            controls(base,entry['selected'],graphs)
    check(plain(bills['live'])==dict(steps=sum(x['steps'] for x in row['path'])),'live cost')
    for n,suffix in ((16,''),(32,'32')):
        for name in EDIT:
            arm = name+suffix
            rows = paid[:n][::-1] if name=='reverse' else paid[:n]
            editor(base,rows,[],plain(bills[arm]),graphs[arm],40 if name=='wide' else 8)
            if name=='edges':
                check(len(graphs[arm])==len(base['graph']),'new state forbidden')
    for name,data in zip(LATER,(paid,paid[:16]*2,paid[:24]),strict=True):
        editor(base,data,memory,plain(bills[name]),graphs[name])


def library(base,paid):
    # Index all distinct one-edge writes by source, command and destination.
    graph = base['graph']
    n = len(graph)
    opts = [(s,a,v) for s,row in enumerate(graph) for a,w in enumerate(row)
            for v in range(n) if v!=w]
    tables = np.tile(np.asarray(graph,dtype=np.uint8),(1+len(opts),1,1))
    for j,(s,a,v) in enumerate(opts,1):
        tables[j,s,a] = v
    # Aggregate all visits in one flat histogram.
    stride = 4*n
    ids = np.arange(len(tables))
    bins = []
    for w,y in paid:
        state = np.zeros(len(tables),int)
        bins.append(y[0]+stride*ids)
        for a,v in zip(w,y[1:],strict=True):
            state = tables[ids,state,a]
            bins.append(v+4*state+stride*ids)
    votes = np.bincount(np.concatenate(bins),minlength=stride*len(tables))
    hits = votes.reshape(len(tables),n,4).max(2).sum(1)
    tied = np.flatnonzero(hits==max(hits))
    return tables[tied[0]].tolist(),dict(steps=len(tables)*sum(len(w) for w,y in paid),
                                         tested=len(tables),ties=len(tied))


@lru_cache(1)
def scripts(public):
    return r.script_bank(json.loads(public))


def rivals(base,paid,target,graphs,bills,n):
    suffix = '' if n==16 else '32'
    def compare(name,g,bill=None):
        tag = name+suffix
        check(graphs[tag]==g,'rival '+tag)
        if bill is not None:
            check(plain(bills[tag])==bill,'cost '+tag)
    compare('library',*library(base,paid))
    machines,counts = witness(base,paid,15000)
    compare('witness',machines[0],counts)
    cost = plain(bills['enumerate'+suffix])
    if compatible(base,paid):
        for name in CONVENTIONAL[2:]:
            compare(name,base['graph'])
        check(cost==dict(base=True,steps=sum(len(w) for w,y in paid)),'base work')
        return cost['steps'],cost['steps']
    raw = scripts(json.dumps(base,sort_keys=True))
    bank,steps = r.filter_bank(base,raw,paid)
    broad,c1,_ = r.rank(base,bank,paid,len(raw))
    compare('broad',broad['main'])
    compare('first',broad['first'])
    legal,charge = restrict(base,bank)
    filtered,c2,_ = r.rank(base,legal,paid,len(raw))
    compare('filtered',filtered['main'])
    compare('filtered_first',filtered['first'])
    check(cost==dict(base=False,broad=c1,filter=charge,filtered=c2,steps=steps),'enumeration')
    graph = target['graph']
    full = bytes(sum(graph,[])+([target['labels'][-1]]
                if len(graph)>len(base['graph']) else [0]*4+[4]))
    check(full in set(map(bytes,legal)),'target missing')
    extra = charge.get('refinement_edges',0)+charge.get('pair_edges',0)
    return steps+c1['ranking_steps'],steps+c2['ranking_steps']+extra


def inspect(row):
    h,i,k = (row[name] for name in ('group','case','kind'))
    seed,tape = 967600+100*h+i,TAPES[16*h+i]
    check((row['key'],row['tape'])==(seed,tape),'allocation')
    base,target = r.world(seed,k)
    check(row['base']==base,'source')
    paid,buyer = historical(base,target,tape)
    logged = row['buyer'].copy()
    logged['bill'] = plain(logged['bill'],'cpu_ns')
    tokens = logged.pop('edits')
    check(r.sha(logged)==r.sha(buyer),'purchases')
    check(r.sha(row['paid'])==r.sha(paid),'ordered transcript')
    check(apply(base,tokens,True)[0]==buyer['graph'],'buyer opcodes')
    graphs,bills,results = row['graphs'],row['bills'],row['results']
    check(set(graphs)==THIRTY_TWO and set(bills)==BILLS and set(results)=={'16','32'},'allocation')
    check(graphs['buyer']==buyer['graph'] and graphs['start']==base['graph']
          and graphs['reference']==target['graph'],'host anchors')
    trajectory(row)
    advances = {arm:bill['steps'] for arm,bill in bills.items() if not arm.startswith('enumerate')}
    masks = {}
    for n,suffix in ((16,''),(32,'32')):
        broad,filtered = rivals(base,paid[:n],target,graphs,bills,n)
        advances['broad'+suffix],advances['filtered'+suffix] = broad,filtered
        masks[str(n)] = check_grades(graphs,paid[:n],target,results[str(n)],n)
    return advances,masks


def audit():
    hashes = []
    counts = Counter()
    costs = Counter()
    masks = []
    blocks = {}
    for h in range(8):
        cohort,digest = group(h)
        hashes.append(digest)
        for row in cohort:
            try:
                advances,seen = inspect(row)
            except Exception as e:
                raise ValueError((h,row['case'],row['kind'])) from e
            masks.append(seen)
            counts.update(commands=sum(len(w) for w,y in row['paid']),buyers=8,
                          active=row['buyer']['bill']['active'])
            for name,v in advances.items():
                costs[name] = max(costs[name],v)
                counts['over'] += int(v>10**7)
            for n,res in row['results'].items():
                block = blocks.setdefault(row['kind']+'_'+n,dict(scores={},stats=Counter()))
                stats = block['stats']
                live = res['live']
                edits = row['path'][-1]['selected']
                stats.update(cut=int(bool(edits)),first_state=int(bool(edits) and edits[0][0]=='state'),
                  added=int(len(row['graphs']['live'])>len(row['base']['graph'])),
                  unseen=int(not all(seen[n]['live'])),miss=int(not live['exact']),
                  contradicted=int(not r.matches(row['graphs']['live'],live['labels'],row['paid'][:int(n)])),
                  cut_improves=int(res['cut']['correct']>live['correct']),
                  cut_harms=int(res['cut']['correct']<live['correct']),
                  cold_same=int(live['hash']==res['cold' if n=='16' else 'cold32']['hash']))
                for arm,score in res.items():
                    saved = block['scores'].setdefault(arm,[0,0])
                    saved[0] += score['correct']
                    saved[1] += int(score['exact'])
                    counts['grades'] += 1
    return dict(groups=hashes,visited_sha=r.sha(masks),counts=counts,maxima=costs,blocks=blocks)


if __name__=='__main__':
    print(json.dumps(audit(),sort_keys=True))
