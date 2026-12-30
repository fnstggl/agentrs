"""Practice once on each block. Training order is independent of wall time."""
import json
from pathlib import Path
import resource
import sys
import time
import torch
from lab.coupling import batch, initialize, objective
from lab.graph import check
from work.route import digest, canonical, commit_once, atomic
from aggregate.train import serialize, key, SNAPS


def train(root, mode, end=500):
    source = root/'practice'
    index = json.loads((source/'index').read_bytes())
    dest = root/('train-'+mode)
    dest.mkdir(exist_ok=True)
    behavior = 'live' if mode == 'parity' else mode
    files = ['reconcile/train.py', 'reconcile/practice.py', 'aggregate/train.py',
             'lab/coupling.py', 'lab/exchange.py', 'lab/linkage.py']
    commit_once(dest/'lock', canonical(dict(data=digest(canonical(index)), mode=behavior,
                sources={f:digest(Path(f).read_bytes()) for f in files})))
    net = initialize(behavior)
    opt = torch.optim.Adam(net.parameters(), lr=.003)
    ledger = []
    state = dest/'state.pt'
    if state.exists():
        save = torch.load(state, weights_only=True)
        ledger = save['ledger']
        net.load_state_dict(save['net'])
        opt.load_state_dict(save['optimizer'])
        check(not ledger or ledger[-1]['sha'] == key(net))
    def snapshot():
        n = len(ledger)
        if n not in SNAPS:
            return
        p = dest/f'{n}.pt'
        if not p.exists():
            commit_once(p, serialize(net.state_dict()))
        reload = initialize(behavior)
        reload.load_state_dict(torch.load(p, weights_only=True))
        check(key(net) == key(reload))
        print(n*20, key(net), flush=True)
    snapshot()
    for j in range(len(ledger), end):
        start = time.process_time()
        wall = time.monotonic()
        sample = json.loads((source/f'{j}.json').read_bytes())[0]
        check(len(sample) == 20 and digest(canonical(sample)) == index[j])
        data = batch(sample)
        opt.zero_grad(set_to_none=True)
        loss = objective(net, data, behavior == 'shuffled')
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 2., error_if_nonfinite=True)
        opt.step()
        ledger.append(dict(block=j, grad=float(norm), excess=loss.item(), sha=key(net),
                           cpu=time.process_time()-start, wall=time.monotonic()-wall,
                           peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        if (j+1)%5 == 0 or j+1 == end:
            atomic(state, serialize(dict(net=net.state_dict(), optimizer=opt.state_dict(), ledger=ledger)))
        snapshot()
    if len(ledger) == 500:
        commit_once(dest/'steps.json', canonical(ledger))


if __name__ == '__main__':
    train(Path(sys.argv[1]), sys.argv[2], *map(int, sys.argv[3:]))
