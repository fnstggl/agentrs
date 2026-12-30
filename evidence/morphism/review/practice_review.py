"""Independent practice and signed consequence reconstruction. No campaign imports."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from random import Random
import json
import numpy as np


ROOT = Path('morphism/.cache')
BLOCKS = ((0,100),(100,1000),(1000,10000))
VALID = (20000,20256)


def check(ok,condition):
    if not ok:
        raise ValueError(condition)


def digest(value):
    return sha256(json.dumps(value,sort_keys=True,separators=(',',':'),
                             allow_nan=False).encode()).hexdigest()


def practice(h,i):
    rng = Random(684682000+h*50000+i)
    size = rng.randrange(4,6)
    buttons = rng.sample(range(4),4)
    order = [0]+rng.sample(range(1,size),size-1)
    options = rng.sample(range(4),rng.randrange(2,4))
    lamps = (options*3)[:size]
    rng.shuffle(lamps)
    rows = [None]*size
    for j,u in enumerate(order):
        destinations = [order[(j+1)%size],order[j-1],rng.randrange(size),rng.randrange(size)]
        rows[u] = [destinations[buttons.index(a)] for a in range(4)]
    start = dict(graph=rows,labels=lamps)
    table = [list(row) for row in rows]
    current = lamps.copy()
    u,cmd = rng.randrange(size),rng.randrange(4)
    victim = table[u][cmd]
    chosen = rng.choice([j for j in range(size) if j!=victim])
    variant = rng.randrange(16)
    if variant==1:
        current = [(lamp+1)%4 for lamp in current]
    elif 2<=variant<8:
        table[u][cmd] = chosen
    elif variant>=8:
        fork = table[chosen].copy()
        altered = rng.randrange(4)
        fork[altered] = rng.choice([j for j,lamp in enumerate(lamps) if lamp!=lamps[fork[altered]]])
        table.append(fork)
        current.append(lamps[chosen])
        table[u][cmd] = size
    def take(length,number):
        result = []
        for value in rng.sample(range(1<<(length*2)),number):
            state = 0
            actions = []
            outputs = [current[0]]
            for _ in range(length):
                value,a = divmod(value,4)
                state = table[state][a]
                actions.append(a)
                outputs.append(current[state])
            result.append([actions,outputs])
        return result
    bought = take(5,8)+take(6,8)
    if i%2:
        bought.extend(take(7,16))
    future = take(9,32)
    kind = ('keep' if variant==0 else 'relabel' if variant==1 else
            'redirect' if variant<8 else 'copy')
    return (start,bought,future),kind


def cached(h,interval,signature):
    start,end = interval
    with np.load(ROOT/f'credit-{h}-{start}-{end}.npz',allow_pickle=False) as stream:
        check(str(stream['source'])==signature,'source cache tag')
        return {name:stream[name] for name in stream.files}


def check_inputs(h,interval,record):
    hashes = []
    kinds = Counter()
    for i in range(*interval):
        example,kind = practice(h,i)
        hashes.append(digest(example))
        kinds[kind] += 1
    check(digest(hashes)==str(record['hash']),'episode data')
    return kinds


def fingerprint(record):
    return sha256(b''.join(record[k].tobytes() for k in ('features','labels','sizes'))).hexdigest()



def source():
    names = ('lab/patch_editor.py','morphism/practice.py','morphism/teach.py')
    return sha256(b''.join(Path(name).read_bytes() for name in names)).hexdigest()


def check_others():
    kinds = Counter()
    for h in range(1,8):
        for interval in BLOCKS:
            kinds.update(check_inputs(h,interval,cached(h,interval,source())))
    return kinds



def observations(items):
    words,answers = zip(*items)
    longest = max(map(len,words))
    commands = np.zeros((len(words),longest),int)
    labels = np.full((len(words),longest+1),-1,int)
    for j,(a,b) in enumerate(items):
        commands[j,:len(a)] = a
        labels[j,:len(b)] = b
    return commands,labels


def transitions(bank,d):
    graph = np.zeros((len(bank),d,4),int)
    lamps = np.full((len(bank),d),-2,int)
    for i,(edge,lamp,edit) in enumerate(bank):
        graph[i,:len(edge)] = edge
        lamps[i,:len(lamp)] = lamp
    return graph,lamps


def simulate(programs,d,actions,outcomes,future):
    graph,lamps = transitions(programs,d)
    n,u = len(graph),len(actions)
    batch = np.arange(n)[:,None]
    trail = [np.zeros((n,u),int)]
    for cmd in actions.T:
        trail.append(graph[batch,trail[-1],cmd])
    path = np.stack(trail,2)
    states = path+np.arange(n)[:,None,None]*d
    bad = (lamps.reshape(-1)[states]!=outcomes)&(outcomes>=0)
    cost = np.count_nonzero(bad,axis=(1,2))
    measured = states*4+outcomes
    valid = outcomes>=0
    votes = np.bincount(measured[:,valid].ravel(),minlength=n*d*4).reshape(n,d,4)
    head = votes.argmax(2)
    # Utility uses only the terminal responses of the separate nine-step purchases.
    query,answer = future
    end = np.zeros((n,len(query)),int)
    for a in query.T:
        end = graph[batch,end,a]
    reward = np.mean(head[batch,end]==answer[:,-1],1)
    off = (votes.ravel()[measured]<votes.max(2).ravel()[states])&valid
    return dict(path=path,bad=bad,cost=cost,visits=votes.sum(2),reward=reward,off=off)


def children(programs,d,actions,outcomes,report):
    direct,forks = [],[]
    for i,(edge,lamp,edits) in enumerate(programs):
        conflicts = np.flatnonzero(report['bad'][i])
        if not len(conflicts):
            continue
        row,step = divmod(int(conflicts[0]),outcomes.shape[1])
        seen = set()
        for pos in range(step):
            state = int(report['path'][i,row,pos])
            cmd = int(actions[row,pos])
            if (state,cmd) in edits:
                continue
            for v,output in enumerate(lamp):
                if output!=outcomes[row,pos+1]:
                    continue
                item = (i,state,cmd,v,step-pos-1)
                if edge[state][cmd]!=v and (state,cmd,v) not in seen:
                    seen.add((state,cmd,v))
                    direct.append((*item,False))
                code = (state,cmd,output,edge[v])
                if len(edge)<d and code not in seen:
                    forks.append((*item,True))
                    seen.add(code)
    result = []
    for i,state,cmd,v,lag,copy in direct+forks:
        edge,lamp,edits = programs[i]
        replacement = list(edge[state])
        replacement[cmd] = len(edge) if copy else v
        new = edge[:state]+(tuple(replacement),)+edge[state+1:]
        if copy:
            new += (edge[v],)
            lamp = lamp+(lamp[v],)
        result.append((new,lamp,edits|{(state,cmd)}))
    return result,direct+forks


def inputs(root,pointers,pre,post,actions,outcomes):
    edge,lamp,_ = root
    n = len(lamp)
    a,b,c,d,e,f = np.asarray(pointers).T
    old = np.array(edge)[b,c]
    new = np.where(f,n,d)
    votes = pre['visits'][0]
    by_donor = []
    for i,u,cmd,v,lag,copy in pointers:
        src = edge[u][cmd]
        matches = ([j for j in range(n) if lamp[j]==lamp[v] and edge[j]==edge[v]] if copy else [v])
        weights = np.zeros(n+1)
        weights[matches] = 1/len(matches)
        same = sum(x==y for x,y in zip(edge[src],edge[v]))/4
        by_donor.append([weights[u],weights[src],lamp[src]==lamp[v],lamp[u]==lamp[v],
                         same,np.sum(weights*votes)])
    us,prior,identical,self_label,similarity,freq = np.array(by_donor).T
    visit = ((pre['path'][0,:,:-1]==b[:,None,None])&(actions==c[:,None,None])
             &(outcomes[:,1:]>=0))
    before = pre['bad'][0]
    after = post['bad']
    delta = (post['path']!=pre['path'])&(outcomes>=0)
    def count(x):
        return np.log1p(x)/4
    def words(x):
        return np.any(x,axis=-1).mean(1)
    def number(x):
        return np.count_nonzero(x,axis=(1,2))
    fixed,gained = number(before&~after),number(after&~before)
    initial = np.full(len(f),pre['cost'][0])
    broken = post['off']
    columns = [f,e/7,e==0,b==n,new==n,us,prior,identical,self_label,similarity,
               count(votes[b]),count(freq),count(votes[old]),count(post['visits'][np.arange(len(f)),new]),
               count(number(visit)),count(number(visit&before[:,1:])),count(number(visit&~before[:,1:])),
               words(visit),words(delta),count(number(delta)),count(initial),count(post['cost']),
               count(fixed),count(gained),fixed/(1+initial),post['cost']==0,words(after),words(broken),
               count(number(broken)),count(number(after&~broken)),count(np.ones(len(f))),np.zeros(len(f))]
    return np.column_stack(columns).astype(np.float32)


def credit(episode):
    base,rows,goals = episode
    root = tuple(map(tuple,base['graph'])),tuple(base['labels']),frozenset()
    d = len(root[0])+1
    actions,outcomes = observations(rows)
    future = observations(goals)
    state = simulate([root],d,actions,outcomes,future)
    bank,ops = children([root],d,actions,outcomes,state)
    if not ops:
        return None,None,0
    first = simulate(bank,d,actions,outcomes,future)
    x = inputs(root,ops,state,first,actions,outcomes)
    next_bank,more = children(bank,d,actions,outcomes,first)
    delayed = first['reward'].copy()
    if more:
        final = simulate(next_bank,d,actions,outcomes,future)
        groups = [[] for _ in bank]
        for j,op in enumerate(more):
            groups[op[0]].append(j)
        for i,indices in enumerate(groups):
            if not indices:
                continue
            optimum = min(final['cost'][j] for j in indices)
            if optimum<first['cost'][i]:
                chosen = [j for j in indices if final['cost'][j]==optimum]
                delayed[i] = final['reward'][chosen].mean()
    y = np.column_stack([first['reward'],delayed])-state['reward'][0]
    return x,y.astype(np.float32),len(more)


def fresh(h,interval):
    counts = np.zeros(6,int)
    keys,sizes,features,targets = [],[],[],[]
    kinds,empty = Counter(),Counter()
    for j in range(*interval):
        episode,kind = practice(h,j)
        keys.append(digest(episode))
        kinds[kind] += 1
        rows,goals = episode[1:]
        x,y,two = credit(episode)
        one = 0 if x is None else len(x)
        counts += [len(rows),len(goals),sum(len(w) for w,v in rows+goals),
                   sum(len(v) for w,v in rows+goals),one,two]
        sizes.append(one)
        if one:
            features.append(x)
            targets.append(y)
        else:
            empty[kind] += 1
    data = dict(sizes=np.asarray(sizes),features=np.vstack(features),labels=np.vstack(targets),
                counts=counts,hash=np.asarray(digest(keys)))
    return data,kinds,empty


def compare(h,interval):
    data,kinds,empty = fresh(h,interval)
    expected = cached(h,interval,source())
    for name,value in data.items():
        check(np.array_equal(value,expected[name]),f'practice mismatch {h} {interval} {name}')
    check(fingerprint(data)==fingerprint(expected),'slate digest')
    return data,kinds,empty



def rebuilt():
    blocks,summary = {},{}
    for h,interval in [(0,pair) for pair in BLOCKS]+[(j,VALID) for j in range(8)]:
        data,kinds,empty = compare(h,interval)
        blocks[h,interval] = data
        summary[f'{h}_{interval[0]}'] = dict(slate=fingerprint(data),hash=str(data['hash']),
             counts=data['counts'].tolist(),cases=kinds,empty=empty)
    return blocks,summary
