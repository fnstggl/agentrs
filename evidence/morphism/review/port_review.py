"""Development transfer audit using the independent host and scalar search readers."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from random import Random
import base64
import json
import lzma

import numpy as np

from morphism.review import reader as r, panel_check as p
from morphism.public_filter import restrict  # shared conventional diagnostic


TAPES = Random(876129).sample(range(3000000,4000000),128)
WORDS = np.random.default_rng(915863).integers(0,4,size=(96,9),dtype=np.int16)
ARMS = ('intact','deleted','restored','wrong','other','misleading')
RIVALS = ('broad','first','filtered','filtered_first')
check = r.check


def read(stem):
    raw = lzma.decompress(base64.b64decode(Path('morphism',stem+'.xz.b64').read_bytes()))
    return list(map(json.loads,raw.splitlines()))


def renumber(records,new):
    seen = []
    data = bytearray()
    def ref(x):
        if x==new:
            return 9
        if x not in seen:
            seen.append(x)
        return seen.index(x)
    for tag,u,v in records:
        data.extend([tag,ref(u),ref(v)])
    check(len(data)<=9,'wire capacity')
    return bytes(data)+bytes(9-len(data))


def wire(n,path):
    records = []
    for tag,s,a,*rest in path:
        check(tag in ('state','edge'),'instruction')
        records.append((2,s,n) if tag=='state' else (1,s,rest[0]))
    return renumber(records,n)


def wrong(code):
    active = [list(code[i:i+3]) for i in (0,3,6) if code[i]]
    if not active:
        return code
    if active==[[2,0,9]]:
        active = [[1,0,1]]
    else:
        last = active[-1]
        field = 1 if last[0]==2 else 2
        last[field] = int(last[field]==0)
    bad = renumber(active,9)
    check(bad!=code,'mutation')
    return bad


def unifies(n,code,path):
    # Match variables directly, without comparing re-serialized local scripts.
    if code is None:
        return False
    check(len(code)==9,'length')
    if any(code[len(path)*3:]):
        return False
    assignment = {}
    made = False
    for j,tok in enumerate(path):
        tag,s,d = code[3*j:3*j+3]
        if tag!={'state':2,'edge':1}[tok[0]]:
            return False
        if tag==2:
            if made or d!=9:
                return False
            slots = [(s,tok[1])]
        else:
            slots = [(s,tok[1]),(d,tok[3])]
        for name,v in slots:
            if name==9:
                if not made or v!=n:
                    return False
            else:
                if name not in assignment:
                    if name!=len(assignment) or v==n or v in assignment.values():
                        return False
                    assignment[name] = v
                if assignment[name]!=v:
                    return False
        made |= tag==2
    return True


def slate(base,paid,entry):
    # Preserve parent order, testing the first parent unconditionally.
    initial = [entry['selected']]+[a for a in entry['memory'] if a!=entry['selected']]
    parents = []
    for script in initial:
        g,y = p.apply(base,script)
        if not parents or r.matches(g,y,paid):
            parents.append((script,g,y))
    options = list(parents)
    count = len(parents)
    for script,g,y in parents:
        written = {(op[1],op[2]) for op in script}
        if not 0<len(written)<3:
            continue
        for s,row in enumerate(g):
            for a,dest in enumerate(row):
                if (s,a) in written:
                    continue
                for v in range(len(g)):
                    if dest==v:
                        continue
                    count += 1
                    h = g[:s]+[row[:a]+[v]+row[a+1:]]+g[s+1:]
                    if r.matches(h,y,paid):
                        options.append((script+[['edge',s,a,v,'end']],h,y))
    unique = {}
    for path,g,y in options:
        unique.setdefault(tuple(map(tuple,g)),(path,g,y))
    items = list(unique.values())
    check(len(items)>=len(parents),'parents')
    price = (count+len(initial))*len(paid)*max(len(w) for w,v in paid)+(len(items)+1)*864
    bill = dict(seed=len(parents),tested=count,kept=len(items),silent=len(items)-len(parents),
                steps=price,slate=r.sha([v[0] for v in items]))
    return items,bill


def quotient(g,y,head):
    # Distinguish states by iterative elimination on pairs. Count the final
    # no-change iteration too. Number the quotient from reset.
    outputs = list(zip(y,head))
    pairs = {(a,b) for a in range(len(g)) for b in range(len(g)) if outputs[a]==outputs[b]}
    steps = 0
    while True:
        steps += 4*len(g)
        nxt = {(a,b) for a,b in pairs if all(q in pairs for q in zip(g[a],g[b]))}
        if nxt==pairs:
            break
        pairs = nxt
    ids = [min(b for b in range(len(g)) if (a,b) in pairs) for a in range(len(g))]
    order = [ids[0]]
    form = []
    for u in order:
        edges = []
        for v in g[u]:
            if ids[v] not in order:
                order.append(ids[v])
            edges.append(order.index(ids[v]))
        form.append((outputs[u],*edges))
    return tuple(form),steps


def prepare(items,paid,free):
    # Extra head padding never appears in a decoded table.
    graph = np.zeros((len(items),9,4),dtype=np.int16)
    lamps = np.zeros((len(items),9),dtype=np.uint8)
    classes = []
    for i,(script,g,y) in enumerate(items):
        head = r.refit(g,paid)
        classes.append(quotient(g,head if free else y,head))
        graph[i,:len(g)] = g
        lamps[i,:len(g)] = head
    rows = np.arange(len(items))[:,None]
    state = np.zeros((len(items),96),int)
    for command in WORDS.T:
        state = graph[rows,state,command]
    return classes,lamps[rows,state]


def vote(cache,indices):
    classes,pred = cache
    distinct = {}
    work = Counter()
    for j,i in enumerate(indices):
        q,cost = classes[i]
        distinct.setdefault(q,j)
        work.update(refine=cost,traverse=4*len(q))
    reps = list(distinct.values())
    work['future'] = 864*len(reps)
    votes = pred[[indices[j] for j in reps]]
    counts = np.bincount((votes+4*np.arange(96)).ravel(),minlength=384).reshape(96,4)
    scores = counts[np.arange(96),votes].sum(1)
    j = reps[int(scores.argmax())]
    return indices[j],dict(cost=dict(work),best=int(max(scores)),unique=len(reps),
                           support=r.sha(reps),index=j)


def route(base,items,cache,code,shape=False):
    n = len(base['graph'])
    paths = [v[0] for v in items]
    if shape:
        matching = [i for i,path in enumerate(paths) if wire(n,path)[::3]==code]
    else:
        matching = [i for i,path in enumerate(paths) if unifies(n,code,path)]
    chosen,stats = vote(cache,matching or list(range(len(paths))))
    g,_ = p.apply(base,paths[chosen])
    check(g==items[chosen][1],'recipient arguments')
    return g,dict(index=chosen,matched=len(matching),vote=stats,edit=paths[chosen],
                  tested=0 if code is None else len(paths),code=None if code is None else code.hex())


def provenance(donor,source):
    who = (source['group'],source['case'],source['kind'])
    check(who==(donor['group'],donor['case'],donor['kind']) and donor['buyer']=='active','donor')
    base = source['base']
    proof = donor['purchase']
    paid = source['paid'][:12]+proof['rows']
    check(donor['paid']==r.sha(paid+source['paid'][16:]),'donor data')
    check(donor['audit']['signature']==r.sha(proof),'donor audit')
    costs = donor['bills']['live']
    start = [[r.sha({k:v for k,v in z.items() if k not in ('graph','forecasts')}),z['steps']]
             for z in source['path'][:3]]
    check(proof['prefix']==costs['work']['start']==start,'donor prefix')
    price = adjustments = sum(v for s,v in proof['prefix'])
    previous = source['path'][2]['memory']
    check(len(proof['events'])==4,'donor count')
    suffix = []
    for n,event in enumerate(proof['events'],12):
        hidden = ('match','updated','commitment')
        check(event['commitment']==r.sha({k:v for k,v in event.items() if k not in hidden})
              and event['prefix']==r.sha(paid[:n]),'donor commitment')
        check(event['forecast']['word']==paid[n][0],'purchase')
        entry = event['updated']
        check(entry['rows']==r.sha(paid[:n+1]) and entry['previous']==r.sha(previous),'donor update')
        selected,_ = p.apply(base,entry['selected'])
        p.editor(base,paid[:n+1],previous,entry,selected)
        previous = entry['memory']
        suffix.append(entry['signature'])
        price += event['info']['steps']+sum(event['forecast']['cost'].values())+entry['steps']
        adjustments += entry['steps']
    check(proof['steps']==price and costs['work']['steps']==adjustments and
          costs['work']['suffix']==suffix,'donor search charge')
    items,bill = slate(base,paid,entry)
    j,info = vote(prepare(items,paid,entry['compatible']),list(range(len(items))))
    path,g,y = items[j]
    choice = costs['choice']
    check(choice['expansion']==bill and choice['choice']==info and choice['script']==path
          and donor['graphs']['live']==g,'donor export')
    extra = bill['steps']+sum(info['cost'].values())
    check(choice['steps']==extra and costs['steps']==adjustments+extra,'donor export charge')
    return wire(len(base['graph']),path),dict(donor_purchase=price,donor_live=costs['steps'],
          donor_shared=adjustments,donor_export=extra)


def checkpoint(h):
    # Check the cached delayed model against the pinned teaching receipt.
    import torch
    torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    file = Path(f'morphism/.cache/editor-{h}-delayed-10000.pt')
    stored = torch.load(file,map_location='cpu',weights_only=True)
    expected, = [z['model'] for z in read('teaching')
                 if (z['group'],z['mode'],z['end'])==(h,'delayed',10000)]
    digest = sha256()
    for name,value in stored['model'].items():
        digest.update(name.encode())
        digest.update(value.numpy().tobytes())
    check(digest.hexdigest()==expected==stored['metrics']['model'],'weights')
    return stored['model']


def local(base,paid,model):
    from morphism.review.search_review import request
    prior,start = [],[]
    for n in (8,10,12):
        _,entry,_ = request(base,paid[:n],model,prior)
        start.append([r.sha(entry),entry['steps']])
        prior = entry['memory']
    items,details = slate(base,paid,entry)
    return items,entry['compatible'],dict(start=start,slate=details,
                              steps=sum(v for s,v in start)+details['steps'])


def letters(i,k,codes):
    source = codes[i,k]
    opposite = 'compound' if k=='nested' else 'nested'
    return dict(intact=source,deleted=None,wrong=wrong(source),restored=bytes(bytearray(source)),
                other=codes[(i+1)%16,k],misleading=codes[i,opposite])


def recipient(h,i,k):
    seed,tape = 8713000+100*h+i,TAPES[h*16+i]
    base,target = r.world(seed,k)
    observations = []
    for length,n in [(5,8),(6,4)]:
        for j in Random(100*(tape+5)+length).sample(range(4**length),n):
            w = [(j//4**a)%4 for a in range(length)]
            observations.append([w,r.observe(target['graph'],target['labels'],w)])
    return seed,tape,base,observations,target


def conventional(base,paid):
    g = base['graph']
    if r.matches(g,r.refit(g,paid),paid):
        return dict.fromkeys(RIVALS,g),dict(base=True,steps=64)
    all_scripts = r.script_bank(base)
    bank,steps = r.filter_bank(base,all_scripts,paid)
    broad,info,_ = r.rank(base,bank,paid,len(all_scripts))
    filtered,bill = restrict(base,bank)
    legal,extra,_ = r.rank(base,filtered,paid,len(all_scripts))
    return dict(broad=broad['main'],first=broad['first'],filtered=legal['main'],
        filtered_first=legal['first']),dict(base=False,steps=steps,broad=info,filtered=extra,filter=bill)


def grade(g,paid,target):
    result,mask = p.fitted(g,paid,target)
    result['head'] = result.pop('labels')
    return result


def routes(row,items,free,templates,base,paid):
    cache = prepare(items,paid,free)
    check(set(row['routes'])==set(ARMS),'route allocation')
    observed = {}
    for arm in ARMS:
        g,info = route(base,items,cache,templates[arm])
        check(r.sha(info)==r.sha(p.plain(row['routes'][arm])),'binding '+arm)
        observed[arm] = g
    check(observed['restored']==observed['intact'],'restoration')
    for arm in ARMS:
        if not row['routes'][arm]['matched']:
            check(observed[arm]==observed['deleted'],'fallback')
    trial = route(base,items,cache,templates['intact'][::3],shape=True)
    return observed,trial


def inspect(h,i,k,row,model,codes):
    check((row['group'],row['case'],row['kind'])==(h,i,k),'allocation')
    key,tape,base,paid,target = recipient(h,i,k)
    check((row['key'],row['tape'])==(key,tape) and row['base']==base and row['paid']==paid,
          'recipient')
    items,free,details = local(base,paid,model)
    rivals,stats = conventional(base,paid)
    check(p.plain(row['bill'])==dict(details,enumerate=row['bill']['enumerate'])
          and p.plain(row['bill']['enumerate'])==stats,'work or slate')
    observed,trial = routes(row,items,free,letters(i,k,codes),base,paid)
    observed.update(rivals)
    check(row['graphs']==observed,'graphs')
    results = {a:grade(g,paid,target) for a,g in observed.items()}
    check(r.sha(results)==r.sha(row['results']),'fresh grades')
    check(results['intact']==results['restored'],'restore bytes')
    return grade(trial[0],paid,target),trial[1]


def accumulate(block,row,diagnostic):
    routes = dict(row['routes'],opcode=diagnostic[1])
    scores = dict(row['results'],opcode=diagnostic[0])
    for name,grade_row in scores.items():
        z = block.setdefault(name,Counter())
        z.update(hits=grade_row['correct'],exact=int(grade_row['exact']),
                 better_than_deleted=int(grade_row['correct']>scores['deleted']['correct']),
                 worse_than_deleted=int(grade_row['correct']<scores['deleted']['correct']),
                 same_as_deleted=int(grade_row['hash']==scores['deleted']['hash']),
                 same_as_intact=int(grade_row['hash']==scores['intact']['hash']))
        if name in routes:
            d = routes[name]
            code = d['code']
            z.update(matched=int(d['matched']>0),tested=d['tested'],
                 empty=int(code is not None and not any(bytes.fromhex(code))),
                 live_binding=int(d['matched']>0 and bool(d['edit'])),
                 vote_steps=sum(d['vote']['cost'].values()),
                 templates=int(code is not None),wire_bytes=0 if code is None else (3 if name=='opcode' else 9))
            if name!='opcode':
                z.update(same_code=int(code==routes['intact']['code']))
            else:
                z.update(same_letters=int(d['matched']==routes['intact']['matched']))


def audit():
    data = read('transfer')
    check(len(data)==512,'panel size')
    by_kind = {k:{} for k in r.KINDS}
    bill,catalog = Counter(),Counter()
    observations,paired = [],[]
    for h in range(8):
        codes = {}
        donors = read(f'probe-{h}-active')
        original = read(f'panel-{h}')
        check(len(donors)==len(original)==64,'donor group')
        for j,(donor,source) in enumerate(zip(donors,original)):
            i,k = j//4,r.KINDS[j%4]
            check([h,i,k]==[donor[s] for s in ('group','case','kind')],'donor order')
            code,stats = provenance(donor,source)
            codes[i,k] = code
            catalog[code.hex()] += 1
            bill.update(stats)
            bill.update(donor_bytes=len(code),donor_noop=int(not any(code)),
                        donor_copy_only=int(code==bytes([2,0,9])+bytes(6)))
        model = checkpoint(h)
        differences = {k:Counter() for k in r.KINDS}
        for j,row in enumerate(data[64*h:64*h+64]):
            i,k = j//4,r.KINDS[j%4]
            try:
                diagnostic = inspect(h,i,k,row,model,codes)
            except Exception as e:
                raise ValueError((h,i,k)) from e
            accumulate(by_kind[k],row,diagnostic)
            observations.append(diagnostic)
            intact = row['results']['intact']['correct']
            for name,v in dict(row['results'],opcode=diagnostic[0]).items():
                differences[k][name] += intact-v['correct']
            price = row['bill']
            rent = sum(row['routes']['intact']['vote']['cost'].values())
            bill.update(shared=price['steps'],recipient_questions=12,recipient_commands=64,
                        intact_steps=price['steps']+rent)
            bill['max_intact'] = max(bill['max_intact'],price['steps']+rent)
            counter = price['enumerate']
            total = counter['steps']
            if not counter['base']:
                total += sum(counter[name]['ranking_steps'] for name in ('broad','filtered'))
                total += sum(counter['filter'].get(name,0) for name in ('refinement_edges','pair_edges'))
            bill['enumerate'] += total
            bill['max_enumerate'] = max(bill['max_enumerate'],total)
        paired.append(differences)
    return dict(source=r.sha(data),diagnostic=r.sha(observations),by_kind=by_kind,bill=bill,codes=catalog,paired=paired)


if __name__=='__main__':
    print(json.dumps(audit(),sort_keys=True))
