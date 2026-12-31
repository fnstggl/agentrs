"""Evaluator-only maximum hit rate reachable by reranking the identical proposal stream."""
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
from work.route import canonical,commit_once
from lab.runoff import check,fit
from .writer_data import groups
from .local import library
from .host import source,detail,goals


def check_bound():
    rows = []
    for i,(g,k,_),unit in groups():
        if k not in ('Direct','Transit'):
            continue
        q = goals(g)
        chosen = unit['export']['data']['choices']
        tape = unit['paid']['data']
        x,y = tape['x'],tape['y']
        mean = np.array([detail(source(g,k),w)[1] for w in q])
        edge,base = library(x+q)
        data = {}
        for h in ('16','32'):
            live = chosen[h]['records']['live']
            tag = live['selection']['selections']['tuned']
            raw = edge[np.array(live['proposal']['codes'])].sum(1)
            fitted = edge[np.array(live['selection']['after'])].sum(1)
            z = np.vstack([base,fitted,raw])
            caps = [16,32] if h=='16' else [32]
            hits = []
            for n in caps:
                a = np.array([fit(m[:n],y[:n]) for m in z])
                score = (np.abs(z[:,32:]*a[:,None]-mean)<=2).sum(1)
                check(score[tag]==unit['score']['data']['steps'][h]['live_tuned']['fits'][str(n)]['score'][0])
                check(score[34]==unit['score']['data']['steps'][h]['live_first']['fits'][str(n)]['score'][0])
                hits.append(score)
            hmatrix = np.stack(hits,axis=1)
            data[h] = {}
            for name,values in [('chosen',hmatrix[tag:tag+1]),('fitted',hmatrix[:34]),('either',hmatrix)]:
                data[h][name] = dict(point=values.max(axis=0).tolist(),
                                    same=values[values.sum(1).argmax()].tolist())
        rows.append(dict(g=g,k=k,fresh=i<80,result=data))
    totals = defaultdict(lambda:np.zeros(3,dtype=int))
    for r in rows:
        for name in ('chosen','fitted','either'):
            for option in ('point','same'):
                key = '/'.join((('fresh' if r['fresh'] else 'earlier'),r['k'],name,option))
                totals[key] += r['result']['16'][name][option]+r['result']['32'][name][option]
    return dict(rows=rows,totals={k:a.tolist() for k,a in totals.items()})


if __name__=='__main__':
    data = check_bound()
    print(data['totals'])
    if len(sys.argv)>1:
        commit_once(Path(sys.argv[1]),canonical(data)+b'\n')
