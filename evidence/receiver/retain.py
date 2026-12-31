"""Keep distinct initial tests under learned posterior disagreement costs."""
from functools import lru_cache
from itertools import combinations,product
from pathlib import Path
import resource,sys
import numpy as np
from lab.patch_flow import LINEAR,ROUTE,check
from rollup.practice import now,since
from work.route import digest,canonical,commit_once
from .review.solver import Posterior
from .review import approval
from .mass import draw,fingerprint
from .deploy import deploy
from .screen import KINDS,load,freeze
from .disagree import source
from .pair_data import BUYERS

FIVE = BUYERS+('approval',)
ARMS = ('live','hundred','thousand','shuffled','inclusive','flat','directed','common','random','large','exact')


@lru_cache(1)
def matchings():
    terms = sorted((i,b,j,d) for i,j in combinations(range(8),2) for b,d in product(range(2),repeat=2))
    masks = [(1<<i)|(1<<j) for i,b,j,d in terms]
    rules = []
    for i,j,k in combinations(range(len(terms)),3):
        if (masks[i]|masks[j]|masks[k]).bit_count()==6:
            rules.append((terms[i],terms[j],terms[k]))
    check(len(rules)==26880)
    return tuple(rules)


def graph(row):
    m,a,d = map(int,row)
    check(m in (0,1) and 0<=a<26880 and 0<=d<26880)
    return [('latch','recheck')[m],[list(t) for t in matchings()[a]],[list(t) for t in matchings()[d]]]


def weights(root):
    def readings(name,version='cost63-'):
        folder = root/(version+name)
        lock = load(folder/'lock')
        check(version=='cost-' or lock['others']==digest(Path('receiver/others.py').read_bytes()))
        check(lock['code']==digest(Path('receiver/weigh.py').read_bytes())
              and lock['prior']['sources']==source() and lock['shifted']==(name=='shuffled'))
        return load(folder/'steps.json')
    live,shifted = readings('live'),readings('shuffled')
    check(len(live)==len(shifted)==500)
    return dict(live=live[-1]['weights'],hundred=live[4]['weights'],thousand=live[49]['weights'],
                shuffled=shifted[-1]['weights'],inclusive=readings('live','cost-')[-1]['weights'],flat=[1/8]*8,directed=[1.]+[0.]*7)


def rank(draws,order):
    # Keep a new approval first, then the best remaining distinct descriptions.
    used,seen,priority,extras = set(),set(),[],[]
    plain = []
    for j in order:
        i = int(j)
        row = tuple(map(int,draws[i]))
        if row in used:
            continue
        used.add(row)
        if len(plain)<8:
            plain.append(i)
        if row[1] not in seen:
            seen.add(row[1])
            if len(priority)<8:
                priority.append(i)
        elif len(extras)<8:
            extras.append(i)
    chosen = (priority+extras)[:8]
    check(chosen[0]==plain[0] and len(chosen)==len(plain)==min(8,len(used)))
    return chosen,plain,len(used),len(seen)


def offer(draws,values):
    order = np.argsort(values,kind='stable')
    chosen,plain,unique,distinct = rank(draws,order)
    pool = [[float(values[i]),graph(draws[i])] for i in chosen]
    return dict(pool=pool,chosen=chosen,plain=plain,plain_codes=draws[plain].tolist(),unique=unique,
                distinct=distinct,graph=freeze(pool[0][1]),ranks=fingerprint(order))


def costs(features,w,inclusive=False):
    # Fixed reduction order for ties and replay, including small supports.
    value = np.zeros(len(features))
    for j,c in enumerate(w):
        value += features[:,j]*float(c)
    return value/((len(features)-int(not inclusive))*256.)


def infer(x,y,ws):
    t = now()
    p = Posterior()
    for word,bit in zip(x,y,strict=True):
        p.append(word,bit)
    prefix = digest(canonical([x,y]))
    out,meters,logs = {},{},{}
    if p.route or all(not v for _,v in p.data):
        fixed = ROUTE if p.route else LINEAR
        for tag in ARMS[:-1]:
            out[tag] = dict(pool=[[0,fixed]],graph=freeze(fixed),engineering=True)
    else:
        for s,seed in ((2048,19096350),(8192,19196350)):
            start = now()
            samples,features,bill = draw(3,p.data,s,seed)
            meters[f'draw{s}'] = since(start)
            logs[str(s)] = dict(seed=seed,models=fingerprint(samples),distances=fingerprint(features),bill=bill)
            for tag in (ARMS[:-2] if s==2048 else ('large',)):
                start = now()
                if tag=='random':
                    value = np.arange(s)
                elif tag=='common':
                    value = -np.bincount(samples[:,1])[samples[:,1]]
                else:
                    value = costs(features,ws['live' if tag=='large' else tag],tag=='inclusive')
                out[tag] = offer(samples,value)
                meters[tag] = since(start)
    start = now()
    model,stats = approval.fit(x,y)
    meters['exact_ns'] = stats.pop('cpu_ns')
    out['exact'] = dict(pool=[[0,model]],graph=freeze(model),stats=stats)
    meters['exact'] = since(start)
    if logs:
        check(all(d['bill']['count']==stats['count'] for d in logs.values()))
    for row in out.values():
        row['prefix'] = prefix
    meters['total'] = since(t)
    return out,logs,meters


def lock_inputs(root,b):
    files = source()
    for p in ('receiver/retain.py','receiver/review/approval.cpp','receiver/review/approval.py',
              'receiver/others.py','receiver/normalization.md','receiver/weigh.py','receiver/deploy.py','lab/patch_flow.py','receiver/screen.py'):
        files[p] = digest(Path(p).read_bytes())
    return dict(files=files,purchases=load(root/'buy'/b/'key'),weights=weights(root))


def run(root,b,phase):
    check(b in FIVE and phase in ('pool','cold16','cold32'))
    public,stored = root/'buy'/b,root/'pool'/b
    check(len(list(public.glob('*.json')))==80)
    ticket = lock_inputs(root,b)
    if phase!='pool':
        check(len(list(stored.glob('*.json')))==80 and load(stored/'key')==ticket)
    dest = root/phase/b
    dest.mkdir(exist_ok=True,parents=True)
    commit_once(dest/'key',canonical(ticket))
    for g in range(16):
        for k in KINDS:
            name = f'{g}-{k}.json'
            if (dest/name).exists():
                continue
            t = now()
            tape = load(public/name)[0]['tape']
            bill = {}
            if phase=='pool':
                choices,logs = {},{}
                for n in (16,32):
                    models,logs[str(n)],bill[str(n)] = infer(tape['x'][:n],tape['y'][:n],ticket['weights'])
                    choices.update({f'{tag}-{n}':r for tag,r in models.items()})
                data = dict(choices=choices,draws=logs)
            else:
                decisions = load(stored/name)[0]['choices']
                data = deploy(g,k,int(phase[4:]),tape,decisions)
            bill.update(time=since(t),peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            commit_once(dest/name,canonical([data,bill]))
        print(phase,b,g,flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2],sys.argv[3])
