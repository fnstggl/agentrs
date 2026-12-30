"""Learn a local correction to pair evidence, sharing competition through endpoints."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as nnf
from .exchange import features, effect, A, B, check


def batch(rows):
    x, weight, valid, start, delta, labels = [], [], [], [], [], []
    for row in rows:
        spec = row['pivot']
        f, r = features(spec, row['x'], row['paid'])
        z, u, v = effect(spec, row['future'])
        n = len(r)
        check(n in (36, 108))
        x.append(np.pad(f, ((0, 108-n), (0, 0))))
        weight.append(np.pad(r, (0, 108-n)))
        valid.append(np.arange(108)<n)
        start.append(z)
        delta.append(np.pad(u+v, ((0, 108-n), (0, 0))))
        labels.append(row['labels'])
    return tuple(torch.tensor(np.asarray(v), dtype=torch.float32) for v in (x, weight, valid, start, delta, labels))


class Corrector(nn.Module):
    def __init__(self, rounds=3):
        super().__init__()
        self.rounds = rounds
        self.encoder = nn.Linear(14, 16)
        self.step = nn.Linear(32, 16)
        self.score = nn.Linear(16, 1)
        self.register_buffer('incidence', torch.tensor(np.eye(9)[A]+np.eye(9)[B], dtype=torch.float32))

    def forward(self, x, log_odds, valid):
        codes = self.encoder(x)
        state = torch.tanh(codes)
        for _ in range(1, self.rounds):
            p = valid*torch.sigmoid(log_odds+self.score(state).squeeze(-1))
            links = self.incidence[:p.shape[1]]
            # Endpoint messages summarize other proposed rewires of either sensor.
            content = state*p[:, :, None]
            shared = links@(links.T@content)-2*content
            count = links@(links.T@p[:, :, None])-2*p[:, :, None]
            state = torch.tanh(codes+self.step(torch.cat((state, shared/(1+count)), dim=2)))
        return log_odds+self.score(state).squeeze(-1)


def initialize(mode):
    check(mode in ('live', 'single', 'shuffled'))
    torch.manual_seed(441502)
    torch.use_deterministic_algorithms(True)
    return Corrector(1 if mode == 'single' else 3)


def objective(net, data, shuffled=False):
    x, r, valid, base, delta, labels = data
    if shuffled:
        labels = torch.roll(labels, 1, dims=1)
    predicted = net(x, r, valid)
    s = predicted[:, :, None]
    change = nnf.softplus(s+delta)-nnf.softplus(s)
    y = labels[:, None, :].expand_as(change)
    loss = nnf.binary_cross_entropy_with_logits(base[:, None, :]+change, y, reduction='none')
    old = nnf.binary_cross_entropy_with_logits(base, labels, reduction='none')
    # Subtract the paired, parameter-free loss to expose small effects.
    return ((loss-old[:, None, :]).mean(dim=-1)*valid).sum(axis=1).mean()


@torch.no_grad()
def logits(net, f, raw):
    x, anchor = [torch.tensor(a[None], dtype=torch.float32) for a in (f, raw)]
    result = net(x, anchor, torch.ones_like(anchor))
    return result[0].double().numpy()
