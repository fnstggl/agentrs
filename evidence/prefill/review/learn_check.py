"""Independent reconstruction of prefill features, gradient and Adam history."""
from functools import lru_cache
from itertools import product
import json
from math import log, sqrt
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn.functional as F

if __package__:
    from .lesson_check import sha, check, readout, labels, fields
else:
    from lesson_check import sha, check, readout, labels, fields

FILES = ('lab/link_credit.py', 'lab/bindings.py', 'lab/prefill.py', 'lab/infix.py',
         'prefill/learn.py', 'prefill/practice.md', 'prefill/credit.md', 'prefill/lessons.py',
         'aggregate/train.py')
RUNS = ('live', 'parity', 'blind', 'individual', 'shuffled')
CHECKPOINTS = (0, 5, 50, 500)


@lru_cache(None)
def evidence(n, vals, same, reader, target):
    # Preserve binary64 reduction order by indexing an eight-entry outcome array.
    p = 1./n
    data = np.zeros((2, 8))
    width = 1 if same else len(vals)
    for choice in product((0, 1), repeat=width):
        flags = choice*len(vals) if same else choice
        code = sum(b << (3-len(vals)+i) for i, b in enumerate(flags))
        used = [v for v, b in zip(vals, flags) if b]
        for law, value in enumerate((used[-1] if used else 0, min(6, sum(used)))):
            if readout(reader, value) == target:
                data[law, code] = p**sum(choice)*(1-p)**(width-sum(choice))
    result = np.empty((width, 2, 7))
    for j in range(width):
        yes = [bool(i & (1 << (3-len(vals)+j))) for i in range(8)]
        for law in range(2):
            z = data[law].sum()
            a = data[law, yes].sum()
            b = data[law, np.logical_not(yes)].sum()
            ratio = (a/p+1e-10)/(b/(1-p)+1e-10)
            result[j, law] = (np.clip(np.log(ratio), -6, 6), 1, int(a > 0 == b),
                              int(b > 0 == a), int(z == 0), max(-12., np.log(z+1e-10)),
                              a/z if z else 0.)
    return result


def matrix(row):
    n = row['slots']
    data = np.zeros((3*n, 3*n, 2, 7))
    for word, outcome in zip(row['x'][2:], row['y'][2:], strict=True):
        reader = word[-1]-154
        keys, vals = zip(*(divmod(k-7, 7) for k in word[1:-2]))
        unique = tuple(dict.fromkeys(keys))
        observed = 6-outcome if row['y'][0] == 5 else outcome
        scores = evidence(n, vals, len(unique) < len(keys), reader % 7, observed)
        for j, key in enumerate(unique):
            data[key, reader] += scores[j]
    return data


def features(rows):
    w, r = (torch.tensor([row[key] for row in rows]) for key in ('w', 'r'))
    values = np.stack([matrix(row) for row in rows])
    values /= (6, 2, 1, 1, 1, 6, 1)
    x = torch.from_numpy(np.clip(values.reshape(*values.shape[:3], 14), -3, 3).astype('<f4'))
    target = torch.from_numpy(np.stack([labels(row) for row in rows]).astype('<f4'))
    return x, w, r, target


def hashes(batch):
    x, w, r, y = batch
    return dict(features=sha(x.numpy().astype('<f4').tobytes()),
                indices=sha([w.tolist(), r.tolist()]), labels=sha(y.numpy().astype('<f4').tobytes()))


def initial():
    torch.manual_seed(16996350)
    p = {}
    def layer(name, channels, dim=24):
        obj = torch.nn.Linear(channels, dim)
        p[name+'.weight'] = obj.weight
        p[name+'.bias'] = obj.bias
    layer('embed.0', 14)
    for key in ('writers', 'readers'):
        layer(key+'.message', 24)
        layer(key+'.read.0', 48)
        layer(key+'.read.2', 24, 1)
    layer('update.0', 72)
    layer('update.2', 24)
    layer('link.0', 24)
    layer('link.2', 24, 1)
    return p


def fingerprint(weights):
    return sha(b''.join(z.detach().numpy().astype('<f4').tobytes() for z in weights.values()))


def output(params, mode, x):
    def affine(name, tensor):
        return F.linear(tensor, params[name+'.weight'], params[name+'.bias'])

    def two(name, tensor):
        return affine(name+'.2', F.silu(affine(name+'.0', tensor)))

    def pairs(key, state):
        v = affine(key+'.message', state)
        count = v.sum(1)
        moment = torch.einsum('tacs,tads->tcds', v, v)
        pooled = torch.cat((moment, count.unsqueeze(2)+count.unsqueeze(1)), -1)
        return two(key+'.read', pooled)[..., 0]

    slots = x.shape[1]//3
    diagonal = torch.eye(x.shape[1], dtype=torch.bool)
    def weights(z):
        a = torch.sigmoid(z).masked_fill(diagonal, 0.)
        return a/torch.clamp(a.sum(2, keepdim=True), min=1.)

    if mode == 'blind':
        x = x*torch.tensor([0., 1., 0., 0., 0., 0., 0.]*2, dtype=x.dtype)
    h = F.silu(affine('embed.0', x))
    for step in range(3):
        condition = h*0 if mode == 'individual' else h
        ww = pairs('writers', condition.transpose(2, 1))-log(slots-1)
        rr = pairs('readers', condition)-log((3*slots-3)/2)
        if step < 2:
            u = torch.einsum('tij,tjkv->tikv', weights(ww), h)
            v = torch.einsum('tkj,tijv->tikv', weights(rr), h)
            if mode == 'individual':
                u, v = u*0, v*0
            h = h+two('update', torch.cat((h, u, v), dim=-1))
    return two('link', h)[..., 0]-log(slots-1), ww, rr


def chosen(prediction, batch):
    _, w, r, _ = batch
    e, wsim, rsim = prediction
    j = torch.arange(len(w)).view(-1, 1, 1)
    return (e[j, w.unsqueeze(2), r.unsqueeze(1)],
            rsim[j, r.unsqueeze(2), r.unsqueeze(1)], wsim[j, w.unsqueeze(2), w.unsqueeze(1)])


def objective(prediction, batch):
    links, reader, writer = chosen(prediction, batch)
    z = batch[-1]
    def paired(a, effects):
        shared = effects.transpose(1, 2) @ effects
        count = effects.sum(1).unsqueeze(-1)
        mask = 1.-torch.eye(4, dtype=a.dtype)
        err = (count*F.softplus(a)-shared*a)*mask
        return err.sum()/((count*mask).sum().clamp(min=1.))
    base = F.binary_cross_entropy_with_logits(links, z)
    return base+(paired(reader, z)+paired(writer, z.transpose(2, 1)))*.5


def explicit_loss(prediction, batch):
    # Enumerate each directed anchor and each of its three distinct neighbors.
    links, reader, writer = chosen(prediction, batch)
    y = batch[-1]
    terms = [(-F.logsigmoid((2*y-1)*links)).mean()]
    for scores, target in ((reader, y), (writer, y.transpose(1, 2))):
        i, a, b = torch.where(target != 0)
        if not len(i):
            terms.append(scores.sum()*0)
            continue
        c = (b[:, None]+torch.arange(1, 4)) % 4
        z = target[i[:, None], a[:, None], c]
        logits = scores[i[:, None], b[:, None], c]
        terms.append(-.5*F.logsigmoid((2*z-1)*logits).mean())
    return sum(terms)


def step(params, first, second, batch, mode, t):
    obj = objective(output(params, mode, batch[0]), batch)
    gradients = torch.autograd.grad(obj, tuple(params.values()))
    norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in gradients]))
    factor = (2./(norm+1.e-6)).clamp(max=1.)
    with torch.no_grad():
        for (name, weight), grad in zip(params.items(), gradients, strict=True):
            grad.mul_(factor)
            first[name].lerp_(grad, 1-.9)
            second[name].mul_(.999).addcmul_(grad, grad, value=1-.999)
            divisor = second[name].sqrt().div_(sqrt(1-.999**t)).add_(1e-8)
            weight.addcdiv_(first[name], divisor, value=-.003/(1-.9**t))
    return dict(loss=obj.item(), grad=norm.item(), key=fingerprint(params))

def separate(params, mode, x):
    # Alternate double-precision implementation with matrix products and
    # explicit neighbor sums, independent of the replay's tensor contractions.
    def dense(name, a):
        return a @ params[name+'.weight'].T+params[name+'.bias']

    def nonlinear(t):
        return t*torch.sigmoid(t)

    def pair(name, a):
        m = dense(name+'.message', a)
        v = m.permute(0, 3, 1, 2)
        co = (v.transpose(-1, -2) @ v).permute(0, 2, 3, 1)
        bias = m.sum(1)
        s = torch.cat((co, bias[:, :, None]+bias[:, None]), -1)
        z = nonlinear(dense(name+'.read.0', s))
        return dense(name+'.read.2', z).squeeze(-1)

    n = x.shape[1]
    if mode == 'blind':
        selected = torch.zeros_like(x)
        selected[..., [1, 8]] = x[..., [1, 8]]
        x = selected
    h = nonlinear(dense('embed.0', x))
    def peers(p, z):
        w = torch.sigmoid(p)*(1-torch.eye(n, dtype=x.dtype))
        w = w/w.sum(-1, keepdim=True).clamp(min=1.)
        return (w @ z.flatten(2)).reshape_as(z)
    for k in range(3):
        signal = h*0. if mode == 'individual' else h
        w = pair('writers', signal.transpose(2, 1))+log(3/(n-3))
        r = pair('readers', signal)+log(2/(n-3))
        if k < 2:
            sender = peers(w, h)
            recipient = peers(r, h.transpose(2, 1)).transpose(1, 2)
            scale = float(mode != 'individual')
            new = torch.cat([h, sender*scale, recipient*scale], -1)
            h = h+dense('update.2', nonlinear(dense('update.0', new)))
    y = dense('link.2', nonlinear(dense('link.0', h))).squeeze(-1)+log(3/(n-3))
    return y, w, r


def differential(params, mode, batch):
    x, w, r, labels_now = batch
    data = x.double(), w, r, labels_now.double()
    p = {k: v.detach().double().requires_grad_() for k, v in params.items()}
    a = objective(output(p, mode, data[0]), data)
    b = explicit_loss(separate(p, mode, data[0]), data)
    grad = [torch.autograd.grad(loss, tuple(p.values())) for loss in (a, b)]
    d = max((u-v).abs().max().item() for u, v in zip(*grad, strict=True))
    loss_diff = (a-b).abs().item()
    check(max(d, loss_diff) < 1e-9, 'independent double-precision gradient')
    return loss_diff, d


def identical(a, b):
    check(a.keys() == b.keys() and all(torch.equal(v, b[k]) for k, v in a.items()), 'snapshot')


def load(folder):
    return torch.load(folder, map_location='cpu', weights_only=True)


def verify(root):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    index = json.loads((root/'lessons/index').read_bytes())
    check(len(index) == 500, 'batch count')
    files = {path: sha(Path(path).read_bytes()) for path in FILES}
    training = {}
    summary = {}
    def folder(run):
        return root/f'effect-{run}'
    for run in RUNS:
        mode = 'live' if run == 'parity' else run
        source = dict(history=sha(index), mode=mode, files=files)
        track = json.loads((folder(run)/'steps.json').read_bytes())
        check(json.loads((folder(run)/'lock').read_bytes()) == source, 'source')
        state = load(folder(run)/'state.pt')
        check(state['lock'] == source and state['steps'] == track and len(track) == 500, 'state')
        params = initial()
        identical(params, load(folder(run)/'0.pt'))
        if mode not in training:
            training[mode] = dict(p=params, first={k: torch.zeros_like(v) for k, v in params.items()},
                                  second={k: torch.zeros_like(v) for k, v in params.items()},
                                  runs={}, loss_delta=0., grad_delta=0.)
        training[mode]['runs'][run] = state
        summary[run] = dict(clipped=0, checkpoints=[fingerprint(params)])
    for j in range(500):
        rows = json.loads((root/f'lessons/{j}.json').read_bytes())[0]
        check(sha(rows) == index[j] and [r['i'] for r in rows] == list(range(20*j, 20*j+20)),
              'history integrity')
        raw = features(rows)
        for mode, t in training.items():
            batch = raw if mode != 'shuffled' else (*raw[:3], torch.cat([raw[3][10:], raw[3][:10]]))
            if j in (0, 4, 49, 99, 499):
                a, b = differential(t['p'], mode, batch)
                t['loss_delta'] = max(t['loss_delta'], a)
                t['grad_delta'] = max(t['grad_delta'], b)
            step_key = hashes(batch)
            step_key.update(step(t['p'], t['first'], t['second'], batch, mode, j+1), block=j)
            for run, state in t['runs'].items():
                recorded = state['steps'][j]
                for field, value in step_key.items():
                    check(recorded[field] == value, f'{run} update {j+1} {field}')
                summary[run]['clipped'] += int(recorded['grad'] > 2.)
                if j+1 in CHECKPOINTS:
                    identical(t['p'], load(folder(run)/f'{j+1}.pt'))
                    summary[run]['checkpoints'].append(step_key['key'])
    for mode, t in training.items():
        for run, state in t['runs'].items():
            identical(t['p'], state['net'])
            for idx, name in enumerate(t['p']):
                opt = state['opt']['state'][idx]
                check(opt['step'].item() == 500 and torch.equal(opt['exp_avg'], t['first'][name])
                      and torch.equal(opt['exp_avg_sq'], t['second'][name]), 'Adam state')
            summary[run].update(loss_delta=t['loss_delta'], grad_delta=t['grad_delta'])
    return dict(runs=summary, history=sha(index), source=sha(files),
                updates=500*len(training), comparisons=500*len(RUNS), differential=5*len(training))


if __name__ == '__main__':
    print(json.dumps(verify(Path(sys.argv[1])), separators=(',', ':'), sort_keys=True))
