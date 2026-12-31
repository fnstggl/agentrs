"""Exploratory finite-panel contrasts conditional on one practice history."""
from math import log,sqrt
from pathlib import Path
import json
import sys
import numpy as np
from work.route import canonical
from lab.rollup import check
from .writer import ARMS


def contrasts(root):
    contrasts = {}
    for k in ('branch','path'):
        panels = []
        for i in range(16):
            name = f'{i}-{k}-grade.json'
            arms = json.loads((root/'writer'/'active'/name).read_bytes())[0]['arms']
            base = json.loads((root/'active'/name).read_bytes())[0]['scores']
            panels.append((arms,base))
        for how in ('direct','hybrid'):
            for n in ('16','32'):
                other = [a for a in ARMS if a!='live']+['search-16']
                if n=='32':
                    other.append('search-32')
                for a in other:
                    pairs = []
                    for arms,base in panels:
                        live = arms['live'][how][n]['last']
                        v = (arms[a][how] if a in ARMS else base[a])[n]['last']
                        pairs.append(live-v)
                    contrasts['/'.join((k,how,n,a))] = pairs
    return contrasts


def report(root):
    pairs = contrasts(root)
    # Jointly resample 16 whole groups. Conditional only. Use one
    # max-deviation over both budgets, structural classes and all contrasts.
    z = np.array(list(pairs.values()),dtype=float)/128
    check(z.shape==(68,16))
    rng = np.random.default_rng(2895412)
    maxima = []
    center = z.mean(1)
    for _ in range(50):
        draws = rng.multinomial(16,np.ones(16)/16,size=2000)
        means = z@draws.T/16
        maxima.extend(np.max(np.abs(means-center[:,None]),axis=0))
    radius = float(np.quantile(maxima,.95,method='higher'))
    # Simultaneous finite-sample comparison under independent group sampling.
    bound = sqrt(2*log(2*len(z)/.05)/16)
    out = {}
    for (name,d),m in zip(pairs.items(),center,strict=True):
        def interval(r):
            return [max(-100,100*(m-r)),min(100,100*(m+r))]
        out[name] = dict(counts=d,points=100*m,resample=interval(radius),bounded=interval(bound))
    return dict(bootstrap_radius_points=100*radius,bounded_radius_points=100*bound,results=out)


if __name__=='__main__':
    print(canonical(report(Path(sys.argv[1]))).decode())
