"""One-step and two-step purchase values evaluated only on available replies."""
import gzip
import json
from random import Random
import sys
import numpy as np
import torch
from .interface import OPEN,history,invert,prices
from .network import load
from .records import (CACHE,ROOT,path,commit_once,require,measure,archive,read,canonical,digest)
from .value_features import propose,menu,frequencies,latent,features

POLICIES = dict(two=('two',10000),one=('one',10000),few=('two',100),medium=('two',1000),
                scramble=('shuffled',10000),exposure=('blind',10000),
                zero=(None,0),variance=(None,0))


def setup():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    priors = json.loads(gzip.decompress(path('smoothed').read_bytes()))
    values = json.loads(gzip.decompress(path('value_theta').read_bytes()))
    table = []
    for h,(prior,rows) in enumerate(zip(priors,values,strict=True)):
        item = prior['models'][0]
        require(prior['h']==rows['h']==h==item['h'] and item['variant']=='exceptions','buyer')
        require(item['sha']==digest(canonical(item['theta'])),'wrong weights')
        weights = {(r['kind'],r['n']):np.array(r['coef']) for r in rows['models']}
        require(len(weights)==12,'conditions')
        table.append((load(item['theta']),weights,item['sha']))
    require(len(table)==8,'histories')
    return table


def menu_seeds():
    rng,blind = Random(382612),Random(382613)
    return [(rng.getrandbits(64),blind.randrange(6)) for _ in range(30)]


def decision(policy,model,x,y,seed,random_index,evidence=None):
    net,weights,trained = model
    n = np.array([len(x)])
    freq = frequencies(np.array([x]),n,25)
    mode,dose = POLICIES[policy]
    params = weights.get((mode,dose))
    if mode=='blind':
        prior,strength = None,None
    else:
        through = n if evidence is None else np.array([evidence])
        prior = latent(net,[x],[y],through,25)
        strength = prior[2][0]
    words = menu(propose(seed,25),strength,freq[0],mode=='blind')
    u,probs = features(np.array([words]),freq,n,prior)
    if policy=='zero':
        values = np.zeros(6)
        index = random_index
    else:
        values = ((probs*(1-probs)).sum(2)[0] if policy=='variance' else u[0]@params)
        index = int(np.argmax(values))
    require(np.isfinite(values).all(),'utility')
    display = None if probs is None else ((1-probs) if invert(y) else probs)[0].tolist()
    return dict(words=words,chosen=index,utility=values.tolist(),forecast=display,
                state=digest(u.tobytes()),mode=None if prior is None else float(prior[1][0]),
                prior=trained if prior is not None else None,
                weights=digest(params.tobytes()) if params is not None else None)


def execute(policy,model,ask):
    x,y,log = [],[],[]
    key = menu_seeds()
    for i in range(32):
        if i<2:
            word = list(OPEN[i])
        else:
            item = decision(policy,model,x,y if policy!='exposure' else None,*key[i-2])
            word = item['words'][item['chosen']].copy()
            log.append(dict(before=digest(canonical([x,y,word,item])),work=item))
        y.append(ask(word))
        x.append(word)
    history(x,y,32)
    return dict(x=x,y=y,log=log,sha=digest(canonical([x,y])),
                prices={str(n):prices(n) for n in (16,32)})


def buy(g,k,policy,model):
    from .host import world,meter
    ask = meter(world(g,k),g+100000)
    item,cost = measure(execute,policy,model,ask)
    return dict(g=g,k=k,cost=cost,**item)


def check(tape,other,model):
    x,y = tape['x'],tape['y']
    def rerun():
        def respond(w):
            i = next(position)
            require(x[i]==w,'reset purchase')
            return list(y[i])
        position = iter(range(32))
        replay = execute('two',model,respond)
        require(all(tape[k]==v for k,v in replay.items()),'reset divergence')
        return digest(canonical(replay))
    def vary():
        log = []
        for i,(seed,rnd) in enumerate(menu_seeds(),2):
            stages = {}
            for name,outcomes,length in (
                    ('withheld',y[:i],2),
                    ('exchange',y[:2]+other['y'][2:i],i),
                    ('repeat',(y[:2]*16)[:i],i)):
                d = decision('two',model,x[:i],outcomes,seed,rnd,length)
                stages[name] = dict(word=d['words'][d['chosen']],chosen=d['chosen'],
                                    utility=d['utility'],key=digest(canonical(d)))
            log.append(stages)
        return log
    result,fee = measure(rerun)
    controls,cost = measure(vary)
    return dict(g=tape['g'],k=tape['k'],sha=tape['sha'],source=other['sha'],replay=result,
                fee=fee,cost=cost,controls=controls)


def run(policies):
    table,fee = measure(setup)
    for policy in policies:
        stage = 'actioncheck' if policy=='audit' else 'tapes-'+policy
        require(policy in POLICIES or policy=='audit','policy')
        if path(stage).exists():
            read(stage)
            continue
        p = CACHE/stage
        p.mkdir(parents=True,exist_ok=True)
        files = lambda:sorted(p.glob('setup-*.json'))
        commit_once(p/f'setup-{len(files())}.json',canonical(fee))
        if policy=='audit':
            tapes = read('tapes-two')
            archive(stage,lambda g,k:check(tapes[g,k],tapes[375500+(g-375499)%8,k],table[g-375500]))
        else:
            archive(stage,lambda g,k:buy(g,k,policy,table[g-375500]))
        commit_once(ROOT/(stage+'-setup.json'),canonical([json.loads(f.read_bytes()) for f in files()])+b'\n')


if __name__=='__main__':
    run(sys.argv[1:])
