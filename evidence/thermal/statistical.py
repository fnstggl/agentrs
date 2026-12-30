"""Tempered graph search and local profiling for an aggregate temperature meter."""
from ctypes import CDLL, c_int, c_void_p
from functools import lru_cache
import math
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


_NAMES = ('old','immediate','delayed')
_COUNTERS = ('simulations','starts','proposals','accepted','exchanges','swaps','self',
             'retained_support','support_visits','archive_insertions','evictions',
             'distinct_support','distinct_truncated','profile_simulations','profiles',
             'local_optimum','transfers','cycles')
_STEPS = 8192
_CAPACITY = 65


@lru_cache(None)
def _library():
    source = Path(__file__).resolve().with_name('replicas.cpp')
    with TemporaryDirectory(prefix='thermal-') as tmp:
        obj = Path(tmp)/'thermal.so'
        subprocess.run(['c++','-O3','-std=c++17','-march=native','-shared','-fPIC',
                        str(source),'-o',str(obj)],env=dict(os.environ,TMPDIR=tmp),check=True)
        lib = CDLL(str(obj))
    lib.thermal_search.argtypes = [c_int,c_void_p,c_void_p,c_void_p,c_int,c_int,c_int,
                                   c_void_p,c_void_p,c_void_p]
    lib.thermal_search.restype = c_int
    return lib


def _require(ok,what):
    if not ok:
        raise ValueError(what)


def _data(rows,weights):
    _require(1<=len(rows)<=32,'tape count')
    _require(all(type(x) is int for x in weights) and sorted(weights)==[1,1,2,2,3,3,4,4],
             'weights')
    commands,values = [],[]
    for tape,readings in rows:
        _require(len(tape)==8 and len(readings)==9,'tape shape')
        _require(all(len(x)==8 and all(type(a) is int and -1<=a<=1 for a in x) for x in tape),
                 'command')
        _require(all(type(r) is int for r in readings),'measurement')
        centered = [r-readings[0] for r in readings[1:]]
        _require(all(abs(r)<=162 for r in centered),'range')
        commands.append(tape)
        values.append(centered)
    return tuple(np.asarray(z,np.int16,order='C') for z in (commands,values,weights))


def _decode(key):
    return [[(key>>j)&7,(key>>(j+3))&7,(key>>(j+6))&1] for j in range(0,64,8)]


def _score(record,m,noisy):
    family,sse,n1,n2,miss = map(int,record)
    ll = None
    if not miss:
        ll = (m*math.log(6/16)+n1*math.log(4/6)+n2*math.log(1/6)) if noisy else 0.
    return dict(family=_NAMES[family],sse=sse,ones=n1,twos=n2,violations=miss,log_likelihood=ll)


def _run(rows,weights,noisy,cycles,steps):
    _require(type(noisy) is bool,'noise flag')
    _require(type(cycles) is int and 1<=cycles<=64,'cycles')
    _require(type(steps) is int and 1<=steps<=32768,'steps')
    x,y,w = _data(rows,weights)
    codes = np.zeros(_CAPACITY,np.uint64)
    record = np.zeros((_CAPACITY,5),np.int64)
    counters = np.zeros((3,len(_COUNTERS)),np.int64)
    n = _library().thermal_search(len(rows),x.ctypes.data,y.ctypes.data,w.ctypes.data,
                                  int(noisy),cycles,steps,codes.ctypes.data,
                                  record.ctypes.data,counters.ctypes.data)
    _require(1<=n<=_CAPACITY,'kernel result')
    results = [_score(q,len(rows)*8,noisy) for q in record[:n]]
    costs = dict(zip(_NAMES,(dict(zip(_COUNTERS,map(int,row))) for row in counters)))
    for name,c in costs.items():
        _require(c['simulations']==c['starts']+c['proposals']-c['self']+
                 c['profile_simulations']+c['transfers'],'simulation accounting')
        _require(c['retained_support']==sum(r['family']==name and not r['violations']
                                             for r in results),'support accounting')
    support = sum(c['retained_support'] for c in costs.values())
    # Use finite likelihood when available. Otherwise return the closest
    # squared-error representatives of the three families as a fallback.
    if support:
        ids = list(range(support))
    else:
        ids = []
        seen = set()
        for i,r in enumerate(results):
            if r['family'] not in seen:
                ids.append(i)
                seen.add(r['family'])
    selected = [_decode(int(codes[i])) for i in ids]
    spent = sum(c['simulations'] for c in costs.values())
    attempts = sum(c['proposals'] for c in costs.values())
    distinct = sum(c['distinct_support'] for c in costs.values())
    profile_cap = int(any(not costs[name]['local_optimum'] for name in _NAMES[1:]))
    summary = dict(best=results[0],by_family=costs,support=support,
                   support_seen=distinct,distinct_truncated=max(c['distinct_truncated']
                   for c in costs.values()),archive_capped=int(support<distinct),
                   fallback=int(not support),complete=0,cycles_limit=cycles,steps=steps,
                   cycles_used=costs['delayed']['cycles'],profile_capped=profile_cap,
                   simulations=spent,frames=spent*len(rows)*8,proposals=attempts,
                   cycles_capped=int(costs['delayed']['cycles']==cycles),
                   scores=[results[i] for i in ids])
    return selected,summary


def bank(rows,weights,noisy=True):
    """Return (graphs, stats), best first. Scores align with returned graphs."""
    return _run(rows,weights,noisy,48 if len(rows)<=16 else 32,_STEPS)


def solve(rows,weights,noisy=True):
    """Return (graph, stats). A zero-likelihood fallback is marked explicitly."""
    graphs,stats = bank(rows,weights,noisy)
    del stats['scores']
    return graphs[0],stats
