"""Apply the revived conventional solver, including its full anchor search."""
import sys
from lab.council import build
from .records import read,archive,measure,require
from .fit import fit
from .challenge import solve


def fit_one(x,y):
    rec = solve(x,y)
    return dict(rec,raw=build(rec['appeal'],rec['ranks']).dump())


def stage(tape,reference):
    require(tape['sha']==reference['sha'],'tape mismatch')
    arms = {}
    for n,suffix in [(16,''),(32,'-cold')]:
        item,cost = measure(fit_one,tape['x'][:n],tape['y'][:n])
        baseline = reference['arms']['projected'+suffix]
        require(item['work']['anchor']==[baseline['appeal'],baseline['ranks']],'conventional origin')
        arms['challenge'+suffix] = dict(item,cost=cost)
    return arms


if __name__=='__main__':
    b = sys.argv[1]
    tapes,refs = read('tapes-'+b),read('fit-'+b)
    archive('strong-'+b,lambda g,k:fit(tapes[g,k],lambda t:stage(t,refs[g,k])))
