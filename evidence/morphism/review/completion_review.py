"""Independent greedy seeds, compatible extensions, training labels and selection."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import base64
import json
import lzma
import numpy as np
import torch
from torch import nn

if __package__:
    from . import practice_review as p, reader as r
else:
    import practice_review as p, reader as r

check = p.check
torch.set_num_threads(1)
if torch.get_num_interop_threads()!=1:
    torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)


def run_table(g,x,all_steps=False):
    state = np.zeros((len(g),len(x)),int)
    identity = np.arange(len(g))[:,None]
    trail = [state]
    for a in x.T:
        state = g[identity,state,a]
        if all_steps:
            trail.append(state)
    return np.stack(trail,2) if all_steps else state


def evaluate(g,lamps,task):
    actions,y = task
    states = run_table(g,actions,True)
    n,d = lamps.shape
    index = np.arange(n)[:,None,None]*d+states
    valid = y>=0
    wrong = (lamps.ravel()[index]!=y)&valid
    cost = np.count_nonzero(wrong,axis=(1,2))
    targets = (4*index+y)[:,valid]
    counts = np.bincount(targets.ravel(),minlength=4*n*d).reshape(n,d,4)
    return dict(path=states,bad=wrong,cost=cost,head=counts.argmax(2),visits=counts.sum(2),
                fits=(counts.max(2).sum(1)==np.sum(valid)))


def greedy(base,rows):
    # Empirical loss order alone is enough to reconstruct this seeded beam.
    root = tuple(map(tuple,base['graph'])),tuple(base['labels']),frozenset()
    bank = [root]
    scripts = [[]]
    d = len(root[0])+1
    task = p.observations(rows)
    before = evaluate(*p.transitions(bank,d),task)
    steps = sum(len(w) for w,v in rows)
    if before['fits'][0]:
        return [],[],steps
    steps += task[0].size
    records = {root[:2]:(int(before['cost'][0]),0,[])}
    for _ in range(3):
        children,changes = p.children(bank,d,*task,before)
        if not children:
            break
        measured = evaluate(*p.transitions(children,d),task)
        steps += task[0].size*len(children)
        seen = set()
        keep,programs = [],[]
        for j in np.argsort(measured['cost'],kind='stable'):
            identity = children[j][:2]
            if identity in seen:
                continue
            seen.add(identity)
            idx,u,a,v,lag,copy = changes[j]
            edge,labels,_ = bank[idx]
            token = (['state',u,a,labels[v],*edge[v],'end'] if copy else ['edge',u,a,v,'end'])
            updated = scripts[idx]+[token]
            rank = (int(measured['cost'][j]),len(updated))
            if identity not in records or rank<records[identity][:2]:
                records[identity] = (*rank,updated)
            keep.append(j)
            programs.append(updated)
            if len(keep)==8:
                break
        bank = [children[j] for j in keep]
        before = {name:value[keep] for name,value in measured.items()}
        scripts = programs
    choices = sorted(records.values(),key=lambda item:item[:2])
    return choices[0][2],[z for a,b,z in choices if z][:7],steps


def decode(base,script):
    g = [tuple(row) for row in base['graph']]
    labels = list(base['labels'])
    touched = set()
    check(len(script)<=3,'script length')
    for op,u,a,*args,end in script:
        check(end=='end' and (u,a) not in touched and 0<=u<len(g) and 0<=a<4,'binding')
        if op=='state':
            v = len(g)
            check(v==len(base['graph']) and (tuple(args[1:]),args[0]) in zip(g,labels),'copy')
            g.append(tuple(args[1:]))
            labels.append(args[0])
        else:
            check(op=='edge' and len(args)==1 and 0<=args[0]<len(g),'edge')
            v = args[0]
        check(g[u][a]!=v,'changed destination')
        g[u] = g[u][:a]+(v,)+g[u][a+1:]
        touched.add((u,a))
    return tuple(g),tuple(labels),frozenset(touched)


@lru_cache(None)
def public():
    return np.random.default_rng(915863).integers(0,4,(96,9),dtype=np.int16)


def descriptors(base,graphs,lamps,active,edits,head,visits,parents):
    n,d = lamps.shape
    terminal = run_table(graphs,public())
    idx = np.arange(n)[:,None]
    output = head[idx,terminal]
    inherited = lamps[idx,terminal]
    root = np.asarray(base['graph'])[None]
    previous = np.asarray(base['labels'])[run_table(root,public())[0]]
    per_command = np.bincount((output+np.arange(96)*4).ravel(),minlength=384).reshape(96,4)
    frequency = (per_command[np.arange(96),output]/n).mean(1)
    global_counts = np.bincount(output.ravel(),minlength=4)
    parent_similarity = np.sum(output[:,None,:]==output[None,:parents,:],axis=(1,2))/(parents*96)
    sources = np.any(edits,2)
    columns = np.any(edits,1)
    changed = (head!=lamps)&active
    outgoing = edits[:,-1].sum(1)
    incoming = np.sum(edits&(graphs==d-1),axis=(1,2))
    loops = np.sum(edits&(graphs==np.arange(d)[None,:,None]),axis=(1,2))
    def log(x):
        return np.log1p(x)/5
    features = [np.arange(n)==0,np.arange(n)<parents,active[:,-1],
             log(edits.sum((1,2))),log(incoming),log(outgoing),log(sources.sum(1)),
             log(columns.sum(1)),log(loops),log((active&(visits==0)).sum(1)),
             log(visits[:,-1]),log((visits*sources).sum(1)),log(np.sum(visits*visits,axis=1)),
             log((changed&(visits>0)).sum(1)),log(changed.sum(1)),
             (terminal==d-1).mean(1),(output!=previous).mean(1),(output==output[0]).mean(1),
             frequency,(output==inherited).mean(1),parent_similarity,log(global_counts[output].mean(1)/n)]
    return np.column_stack(features).astype(np.float32)


def slate(base,rows,chosen,memory):
    d = len(base['graph'])+1
    scripts = [chosen]+[z for z in memory if z!=chosen]
    original = len(scripts)
    parents = [decode(base,z) for z in scripts]
    task = p.observations(rows)
    pre = evaluate(*p.transitions(parents,d),task)
    retained = [j for j in range(len(scripts)) if j==0 or pre['cost'][j]==0]
    parents,scripts = [parents[j] for j in retained],[scripts[j] for j in retained]
    count = len(parents)
    g,l = p.transitions(parents,d)
    edited = np.zeros(g.shape,bool)
    substitutions = []
    for j,(graph,labels,touched) in enumerate(parents):
        for s,a in touched:
            edited[j,s,a] = True
        if 0<len(touched)<3:
            substitutions.extend((j,s,a,v) for s,row in enumerate(graph) for a,t in enumerate(row)
                         if (s,a) not in touched for v in range(len(graph)) if t!=v)
    ix = np.array(list(range(count))+[j for j,s,a,v in substitutions])
    g,l,e = g[ix],l[ix],edited[ix]
    if substitutions:
        _,state,action,dest = np.asarray(substitutions).T
        new = np.arange(count,len(g))
        g[new,state,action] = dest
        e[new,state,action] = True
    response = evaluate(g,l,task)
    tables,selected,paths = set(),[],[]
    for j in range(len(ix)):
        if j>=count and response['cost'][j]:
            continue
        key = g[j].tobytes()
        if key in tables:
            continue
        tables.add(key)
        path = scripts[ix[j]]
        if j>=count:
            parent,s,a,v = substitutions[j-count]
            path = path+[['edge',s,a,v,'end']]
        selected.append(j)
        paths.append(path)
    active = l[selected]>=0
    head = response['head'][selected]
    visits = response['visits'][selected]
    f = descriptors(base,g[selected],l[selected],active,e[selected],head,visits,count)
    silence = sum(j>=count for j in selected)
    bill = dict(seed=count,tested=len(g),kept=len(selected),silent=silence,
                steps=(len(g)+original)*task[0].size+(1+len(selected))*public().size)
    check(count+silence==len(selected),'parent collision after graph deduplication')
    return f,bill,paths,g[selected],head,active.sum(1)


def examples(h):
    features,labels,stats = [],[],Counter()
    groups = {}
    for j in range(1000):
        (base,paid,queries),kind = p.practice(h,j)
        sample = paid[:(8,12,16)[j%3]]
        chosen,memory,steps = greedy(base,sample)
        f,bill,paths,graphs,heads,lengths = slate(base,sample,chosen,memory)
        query,target = p.observations(queries)
        last = run_table(graphs,query)
        outcome = (heads[np.arange(len(f))[:,None],last]==target[:,-1]).mean(1)
        features.append(f)
        labels.append(outcome)
        stats.update(count=len(f),steps=steps+bill['steps']+query.size*len(f),vary=int(len(f)>1))
        prior = outcome[:bill['seed']]
        extra = outcome[bill['seed']:]
        types = groups.setdefault(kind,Counter())
        types['cases'] += 1
        types['different'] += int(outcome.max()>outcome.min())
        if len(extra):
            types.update(extension=1,candidates=len(extra),better=int(extra.max()>prior.max()),
                         worse=int(extra.max()<prior.max()),tied=int(extra.max()==prior.max()),
                         improves=int(extra.max()>prior[0]),
                         ties_best=int((extra==outcome.max()).sum()))
    stats = dict(stats)
    stats.update(features=sha256(np.vstack(features).tobytes()).hexdigest(),
                 goals=sha256(np.concatenate(labels).tobytes()).hexdigest())
    return features,labels,dict(stats),groups


def fingerprint(net):
    h = sha256()
    for name,tensor in net.state_dict().items():
        h.update(name.encode())
        h.update(tensor.detach().numpy().tobytes())
    return h.hexdigest()


def train(h,features,labels,rotate):
    torch.manual_seed(369615+h)
    net = nn.Sequential(nn.Linear(22,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))
    opt = torch.optim.AdamW(net.parameters(),lr=.003)
    batches = []
    for j in range(0,len(features),25):
        interval = features[j:j+25]
        x = torch.from_numpy(np.vstack(interval))
        size = np.asarray(list(map(len,interval)))
        membership = torch.from_numpy(np.repeat(np.arange(len(size)),size))
        targets = labels[j:j+25]
        if rotate:
            targets = [np.r_[a[-1],a[:-1]] for a in targets]
        batches.append((x,torch.as_tensor(np.concatenate(targets),dtype=torch.float32),
                        membership,torch.as_tensor(size,dtype=torch.float32)))
    def demean(v,idx,n):
        pooled = torch.zeros_like(n).index_add(0,idx,v)
        return v-(pooled/n)[idx]
    curve = []
    for _ in range(8):
        for x,y,i,n in batches:
            opt.zero_grad(set_to_none=True)
            prediction = net(x).view(-1)
            residual = demean(prediction,i,n)-demean(y,i,n)
            loss = ((residual.square()+.1*(prediction-y).square())/n[i]).sum()/len(n)
            loss.backward()
            opt.step()
            curve.append(float(loss.detach()))
    return net.eval(),dict(hash=fingerprint(net),loss=float(np.mean(curve)))


def read(name):
    stream = Path(f'morphism/{name}.xz.b64').read_bytes()
    raw = lzma.decompress(base64.b64decode(stream.strip(),validate=True))
    return list(map(json.loads,raw.splitlines())),sha256(raw).hexdigest()


def check_training(h,training,stats):
    x,y,expected,signals = training
    networks = {}
    for key in ('learned','shuffled'):
        networks[key],expected[key] = train(h,x,y,key=='shuffled')
    expected['h'] = h
    check(expected=={k:v for k,v in stats.items() if k not in ('cpu','gather')},'training')
    return networks,signals



def score(features,nets,parents):
    with torch.no_grad():
        predictions = {name:net(torch.from_numpy(features)).view(-1).numpy()
                       for name,net in nets.items()}
    predictions['vote'] = features[:,18]
    predictions['random'] = np.random.default_rng(99813).random(len(features))
    choices = {name:int(logit.argmax()) for name,logit in predictions.items()}
    choices['seed'] = 0
    choices['earlier_only'] = int(predictions['learned'][:parents].argmax())
    return choices,{name:sha256(values.astype('<f8').tobytes()).hexdigest()
                    for name,values in predictions.items()}


def candidates(base,paid,source,record,nets,target,reported):
    f,bill,paths,bank,head,lengths = slate(base,paid,source['selected'],source['memory'])
    check(bill==record['bill'],'terminal work')
    check(r.sha(paths)==record['slate'],'terminal candidates')
    check(sha256(f.tobytes()).hexdigest()==record['features'],'terminal features')
    choices,scores = score(f,nets,bill['seed'])
    check(scores==record['scores'],'rank scores')
    check(choices==record['indices'],'selection')
    check({k:paths[i] for k,i in choices.items()}==record['selected'],'selected scripts')
    # Check every candidate with a product-state BFS. In particular do not
    # use the generating machine's state count as a proxy for inequivalence.
    hits = []
    for j,n in enumerate(lengths):
        if r.split(bank[j,:n].tolist(),head[j,:n].tolist(),
                   target['graph'],target['labels']) is None:
            hits.append(j)
    check(hits==reported,'coverage without size shortcut')
    graphs = {}
    for name,j in choices.items():
        graph = bank[j,:lengths[j]].tolist()
        independent = [list(z) for z in decode(base,paths[j])[0]]
        check(graph==independent,'selected graph')
        graphs[name] = graph
    parent_count = bill['seed']
    after = [j for j in hits if j>=parent_count]
    initial = [j for j in hits if j<parent_count]
    selected = choices['learned']
    stats = Counter(tested=bill['tested'],kept=bill['kept'],silent=bill['silent'],
                    selectable=int(len(paths)>1),exposed=int(len(paths)>parent_count),
                    covered=int(bool(hits)),parent_hit=int(bool(initial)),seed_hit=int(0 in hits),
                    new_hit=int(bool(after) and not initial),choice_hit=int(selected in hits),
                    uses_extra=int(selected>=parent_count),
                    selects_new=int(selected in hits and not initial),
                    loses_parent=int(bool(initial) and selected not in hits),
                    added_hit=int(bool(after)))
    return graphs,stats


def inspect(row,trial,nets):
    h,i,k = row['group'],row['case'],row['kind']
    check([h,i,k]==[trial[m] for m in ('group','case','kind')],'case')
    base,target = r.world(967600+100*h+i,k)
    check(base==row['base'] and row['key']==967600+100*h+i,'base')
    check(trial['paid']==r.sha(row['paid']),'paid digest')
    check(all(r.observe(target['graph'],target['labels'],w)==labels for w,labels in row['paid']),
          'paid outputs')
    sources = {'live':row['path'][-1],'cold':row['bills']['wide'],
               'live32':row['bills']['reopen'],'cold32':row['bills']['wide32']}
    check(set(sources)==set(trial['proposals'])==set(trial['hits']),'cohort')
    graphs,local,counts,grades = {},{},Counter(),{}
    peak = 0
    for name,entry in sources.items():
        n = 32 if name.endswith('32') else 16
        record = trial['proposals'][name]
        result,coverage = candidates(base,row['paid'][:n],entry,record,nets,
                                   target,trial['hits'][name])
        local[name] = coverage
        for key,g in result.items():
            graphs[name+'_'+key] = g
        cost = record['bill']['steps']+entry['steps']
        if name.startswith('live'):
            cost += sum(previous['steps'] for previous in
                        (row['path'][:-1] if n==16 else row['path']))
        peak = max(peak,cost)
        counts['over'] += int(cost>10_000_000)
    check(set(trial['caps'])=={'16','32'},'budgets')
    for n in (16,32):
        cap = trial['caps'][str(n)]
        expected = {key for key in graphs if n==32 or '32' not in key}
        check(set(cap)==expected,'deployment membership')
        for key in sorted(expected):
            g = graphs[key]
            result = r.grade(g,row['paid'][:n],target)
            info = dict(head=result['head'],hash=r.sha(g),correct=round((4**9)*result['q']),
                        exact=result['exact'])
            check(info==cap[key],'deployment')
            if key.endswith('_seed') and '32' not in key:
                previous = row['results'][str(n)]['live' if key.startswith('live') else 'wide']
                check([previous[t] for t in ('hash','correct','exact')]==
                      [info[t] for t in ('hash','correct','exact')],'old seed')
            grades[f'{n}_{key}'] = info
            counts['deployments'] += 1
    return local,counts,grades,peak


def shape_signal(features,labels):
    # Descriptor-level condition only. The command identities and the
    # correctness of the affected exit are deliberately left unconstrained.
    counts = Counter()
    for x,y in zip(features,labels):
        edits,incoming,outgoing,sources,buttons,loops = np.rint(np.expm1(5*x[:,3:9])).astype(int).T
        hit = ((x[:,1]==0)&(x[:,2]==1)&(edits==3)&(incoming==2)&(outgoing==1)&
               (sources==3)&(loops==0))
        if hit.any():
            parent = y[x[:,1]==1].max()
            candidate = y[hit]
            counts.update(slates=1,candidates=len(candidate),better=int(candidate.max()>parent),
                          strictly_best=int(candidate.max()>y[~hit].max()),
                          ties_or_wins=int(candidate.max()==y.max()),
                          beats_parents=int(np.count_nonzero(candidate>parent)))
    return counts


def audit(blocks=None):
    runs,source = read('complete')
    check([q['stats']['h'] for q in runs]==list(range(8)),'history order')
    work,coverage,results,signal,panels = Counter(),{},{},{},[]
    peak = 0
    shape = []
    models = []
    for h,run in enumerate(runs):
        data = examples(h) if blocks is None else blocks(h)
        shape.append(shape_signal(data[0],data[1]))
        nets,groups = check_training(h,data,run['stats'])
        for k,v in groups.items():
            signal.setdefault(k,Counter()).update(v)
        models.append([fingerprint(nets[key]) for key in ('learned','shuffled')])
        panel,digest = read('panel-'+str(h))
        check(len(panel)==len(run['cases'])==64,'group size')
        panels.append(digest)
        for j,(row,case) in enumerate(zip(panel,run['cases'])):
            k = row['kind']
            check((row['group'],row['case'],k)==(h,j//4,r.KINDS[j%4]),'unit identity')
            seen,counters,grades,maximum = inspect(row,case,nets)
            for name,tally in seen.items():
                coverage.setdefault(f'{k}_{name}',Counter()).update(tally)
            for name,result in grades.items():
                results.setdefault(f'{k}_{name}',Counter()).update(
                    exact=int(result['exact']),correct=result['correct'])
            work.update(counters)
            peak = max(peak,maximum)
        work.update(cases=len(panel),practice=run['stats']['count'],training_steps=run['stats']['steps'])
    return dict(source=source,panels=panels,models=models,work=work,peak=peak,
                coverage=coverage,grades=results,signals=signal,shape=shape)


if __name__=='__main__':
    print(json.dumps(audit(),sort_keys=True))
