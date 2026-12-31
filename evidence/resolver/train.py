"""Infer syntax frequencies from paid traces. No hidden state or mechanism labels."""
import gzip
import json
from random import Random
import numpy as np
from .collect import ROOT,measure
from .induce import forecast,component,regularized,em,dictionary
from .syntax import catalog
from .interface import check
from work.route import require,digest,canonical,commit_once


def history(data,seed):
    z = {}
    tables = {'experience':[],'shuffle':[]}
    terms = dictionary(7,2)
    for i,row in enumerate(data):
        x,y = row['trace']['x'],row['trace']['y']
        check(x,y)
        key = canonical(x)
        if key not in z:
            z[key] = forecast(x,terms)
        alt = y[:1]+Random(seed+i).sample(y[1:],31)
        for arm,t in zip(tables,(y,alt)):
            oriented = np.array(t)^y[0]
            cols = []
            for n in (16,32):
                w,_ = component(x[:n],z[key][:n],oriented[:n],2)
                cols.append(regularized(w,n))
            tables[arm].append(cols)
    out = {}
    for arm,rows in tables.items():
        x = np.array(rows)
        fitted = {}
        for n in (0,48,384):
            u = em(x[:n,1])
            prior = np.array(u['weights'])
            # The same future questions in each pair, evaluated only on untouched tasks.
            if n<384:
                for a,raw in tables.items():
                    b = np.array(raw)[max(n,48):]
                    u[a] = float(-np.log2((b[:,1]@prior)/(b[:,0]@prior)).mean()/16)
            fitted[str(n)] = u
        out[arm] = dict(fits=fitted,sha=digest(x.tobytes()))
    return dict(results=out,trajectories=len(data),materialized=len(z),
            twin_evaluations=len(data)*4*len(terms)//21*231,
            terms=len(terms),forecasts=len(z)*32*len(terms))


def run():
    raw = (ROOT/'practice.json.gz').read_bytes()
    data = json.loads(gzip.decompress(raw))
    require(len(data)==4 and all(len(d)==384 for d in data),'practice size')
    fits = []
    for h,d in enumerate(data):
        r,c = measure(history,d,975380+h*1000)
        fits.append(dict(**r,cost=c,fee={k:sum(t['trace']['cost'][k] for t in d)
                                         for k in d[0]['trace']['cost']}))
        print(h,c,flush=True)
        for arm,e in r['results'].items():
            weights = np.array(e['fits']['384']['weights'])
            print(arm,[(int(i),round(float(weights[i]),3)) for i in np.argsort(-weights)[:6]],
               [e['fits'][str(n)]['experience'] for n in (0,48)])
    return dict(source=digest(raw),catalog=catalog(),training=fits)


if __name__=='__main__':
    out=run()
    commit_once(ROOT/'learning.json',canonical(out)+b'\n')
