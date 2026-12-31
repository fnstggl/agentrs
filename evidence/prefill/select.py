"""Choose and lock selective writer graphs from the paid sequences only."""
from pathlib import Path
import resource
import sys
import torch
from aggregate.train import key
from lab.select_writes import initialize
from lab.sparse_writes import dispatch,conservative,learned,check,build
from rollup.practice import now,since
from work.route import canonical,digest,commit_once
from .effects import recover as initial_networks
from .screen import BUYERS,KINDS,load,code
from .review.partial import fit as partial_fit

LEARNED = dict(base=('live',0),short=('live',5),mid=('live',50),live=('live',500),
               blind=('blind',500),individual=('individual',500),predictive=('predictive',500),
               shuffled=('shuffled',500))
ARMS = (*LEARNED,'certain','threshold','partial','large')


def recover(root):
    nets = {}
    history = digest(canonical(load(root/'options/index')))
    for name,(mode,step) in LEARNED.items():
        folder = root/('select-'+mode)
        stamp = load(folder/'lock')
        check(stamp['mode']==mode and stamp['history']==history)
        check(all(digest(Path(f).read_bytes())==h for f,h in stamp['files'].items()))
        net = initialize(mode)
        init = key(net)
        net.load_state_dict(torch.load(folder/f'{step}.pt',weights_only=True))
        steps = load(folder/'steps.json')
        check(key(net)==(steps[step-1]['key'] if step else init))
        nets[name] = net.eval()
    nets['threshold'] = initial_networks(root)['live']
    return nets


def revision():
    files = ('prefill/select.py','prefill/select.md','prefill/options.md','prefill/delayed.md',
             'prefill/retain.py','prefill/effects.py','prefill/review/partial.cpp','prefill/review/partial.py',
             'lab/link_credit.py','lab/select_writes.py','lab/sparse_writes.py','aggregate/train.py')
    return {**code(),**{f:digest(Path(f).read_bytes()) for f in files}}


def freeze(model):
    vm = build(model)
    raw = vm.dump().encode()
    return dict(model=model,sha=digest(raw),cells=len(vm.initial),nodes=len(vm.ops),size=len(raw))


def select(x,y,nets,arm,direct):
    if arm in ('partial','large'):
        return partial_fit(x,y,scale=1 if arm=='partial' else 4)
    if direct is not None:
        return direct,dict(direct=True)
    if arm in ('certain','threshold'):
        return conservative(x,y,nets.get(arm))
    model,signals = learned(nets[arm],x,y)
    return model,dict(logits=[digest(v.astype('<f4').tobytes()) for v in signals])


def fit(x,y,nets):
    graphs,stats,bill = {},{},{}
    direct = dispatch(x,y)
    for name in ARMS:
        t = now()
        model,stats[name] = select(x,y,nets,name,direct)
        cost = since(t)
        t = now()
        graphs[name] = freeze(model)
        bill[name] = dict(search=cost,lock=since(t))
    return dict(prefix=digest(canonical([x,y])),graphs=graphs,stats=stats),bill


def run(root,buyer):
    check(buyer in BUYERS)
    data = root/'buy'/buyer
    folder = root/'select'/buyer
    folder.mkdir(exist_ok=True,parents=True)
    check(load(data/'key')==code())
    t = now()
    nets = recover(root)
    stamp = dict(files=revision(),keys={k:key(net) for k,net in nets.items()})
    commit_once(folder/'key',canonical(stamp))
    if not (folder/'setup').exists():
        commit_once(folder/'setup',canonical(since(t)))
    for g in range(16):
        for k in KINDS:
            name = f'{g}-{k}.json'
            dest = folder/name
            if dest.exists():
                continue
            start = now()
            tape = load(data/name)[0]['tape']
            out = dict(tape=digest(canonical(tape)),locks={})
            bill = {}
            for n in (16,32):
                out['locks'][str(n)],bill[str(n)] = fit(tape['x'][:n],tape['y'][:n],nets)
            bill.update(total=since(start),peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            commit_once(dest,canonical([out,bill]))
        print(buyer,'select',g,flush=True)
    check({k:key(net) for k,net in nets.items()}==stamp['keys'])


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
