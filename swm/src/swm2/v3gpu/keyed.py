"""Random numbers that depend on (key of the problem, name of the phase, position) only. No order of calls, neighbour in the batch or fork can shift them."""
from __future__ import annotations

import functools
import hashlib
import math

import torch

_s = lambda x: x - (1 << 64) if x >= 1 << 63 else x
G1, M1, M2 = _s(0x9E3779B97F4A7C15), _s(0xBF58476D1CE4E5B9), _s(0x94D049BB133111EB)


@functools.lru_cache(1 << 16)
def phase(*name):
    return int.from_bytes(hashlib.sha256("/".join(map(str, name)).encode()).digest()[:8], "big", signed=True)


def mix(x):
    x = (x ^ ((x >> 30) & 0x3FFFFFFFF)) * M1
    x = (x ^ ((x >> 27) & 0x1FFFFFFFFF)) * M2
    return x ^ ((x >> 31) & 0x1FFFFFFFF)


def keys(seed, n, device="cuda"):
    return mix(torch.arange(n, device=device) * G1 + phase("problem", seed))


def sub(key, m):
    """[M] keys -> [M * m] keys of their parts"""
    return mix(key[:, None] + (torch.arange(m, device=key.device) + 1) * G1).flatten()


def bits(key, name, n):
    x = mix(key + phase(*name) if isinstance(name, tuple) else key + phase(name))
    return mix(x[:, None] + (torch.arange(n, device=key.device) + 1)[None] * G1)


def uniform(key, name, *shape):
    """[M, *shape] in (0, 1)"""
    n = math.prod(shape) if shape else 1
    x = ((bits(key, name, n) >> 40) & 0xFFFFFF).float()
    return ((x + 0.5) / (1 << 24)).clamp(max=1 - 2 ** -24).reshape(len(key), *shape)          # the largest draw would otherwise round to one: a place that does not exist


def normal(key, name, *shape):
    n = math.prod(shape) if shape else 1
    x = bits(key, name, n)
    a, b = ((x >> 40) & 0xFFFFFF).float(), ((x >> 12) & 0xFFFFFF).float()
    return (torch.sqrt(-2 * torch.log((a + 0.5) / (1 << 24))) * torch.cos(2 * math.pi * b / (1 << 24))).reshape(len(key), *shape)


def integers(key, name, hi, *shape):
    return (uniform(key, name, *shape) * hi).long().clamp(max=hi - 1)


def choose(p, key, name):
    """One draw for every row of probabilities [M, n] (they need not add up to one)."""
    c = p.double().cumsum(1)
    u = uniform(key, name).double() * c[:, -1]
    x = (c <= u[:, None]).sum(1).clamp(max=p.shape[1] - 1)
    return torch.where(p.gather(1, x[:, None])[:, 0] > 0, x, p.argmax(1))
