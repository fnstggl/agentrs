"""Information-matched proposals. Stop at executable selection, before scoring."""
from pathlib import Path
import resource
import sys
import torch
from aggregate.train import key
from lab.link_credit import scores,initialize
from lab.bindings import infer
from lab.prefill import check
from rollup.practice import now,since
from work.route import canonical,digest,commit_once
from .screen import BUYERS,KINDS,load,freeze,code

ARMS = dict(base=('live',0),short=('live',5),mid=('live',50),live=('live',500),
            blind=('blind',500),individual=('individual',500),shuffled=('shuffled',500))


def recover(root):
    nets = {}
    history = digest(canonical(load(root/'lessons/index')))
    for name,(mode,step) in ARMS.items():
        folder = root/('effect-'+mode)
        stamp = load(folder/'lock')
        check(stamp['mode']==mode and stamp['history']==history)
        check(all(digest(Path(f).read_bytes())==h for f,h in stamp['files'].items()))
        model = initialize(mode)
        init = key(model)
        model.load_state_dict(torch.load(folder/f'{step}.pt',weights_only=True))
        rows = load(folder/'steps.json')
        check(key(model)==(rows[step-1]['key'] if step else init))
        nets[name] = model.eval()
    return nets


def revision(nets):
    files = ('prefill/effects.py','prefill/credit.md','prefill/ablation.md','prefill/learn.py',
             'lab/link_credit.py','aggregate/train.py')
    return dict(files={**code(),**{p:digest(Path(p).read_bytes()) for p in files}},
                keys={n:key(m) for n,m in nets.items()})


def forecast(net,x,y):
    predicted = scores(net,x,y)
    return predicted,[digest(v.astype('<f8').tobytes()) for v in predicted[0]]


def fit(x,y,nets):
    graphs,stats,forecasts,bill = {},{},{},{}
    for name,net in nets.items():
        t = now()
        signal,forecasts[name] = forecast(net,x,y)
        forward = since(t)
        t = now()
        model,stats[name] = infer(x,y,mode='learned',scores=signal)
        choose = since(t)
        t = now()
        graphs[name] = freeze(model)
        bill[name] = dict(forward=forward,choose=choose,lock=since(t))
    return dict(prefix=digest(canonical([x,y])),graphs=graphs,stats=stats,forecast=forecasts),bill


def run(root,buyer):
    check(buyer in BUYERS)
    inputs = root/'buy'/buyer
    check(load(inputs/'key')==code())
    folder = root/'effects'/buyer
    folder.mkdir(exist_ok=True,parents=True)
    t = now()
    nets = recover(root)
    stamp = revision(nets)
    commit_once(folder/'key',canonical(stamp))
    if not (folder/'setup').exists():
        commit_once(folder/'setup',canonical(since(t)))
    for g in range(16):
        for k in KINDS:
            name = f'{g}-{k}.json'
            dest = folder/name
            if dest.exists():
                continue
            t = now()
            tape = load(inputs/name)[0]['tape']
            data = dict(tape=digest(canonical(tape)),locks={})
            bill = {}
            for n in (16,32):
                data['locks'][str(n)],bill[str(n)] = fit(tape['x'][:n],tape['y'][:n],nets)
            bill.update(total=since(t),peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            commit_once(dest,canonical([data,bill]))
        print(buyer,'effects',g,flush=True)
    check(revision(nets)==stamp)


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
