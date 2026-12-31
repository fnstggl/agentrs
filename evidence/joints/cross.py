"""Apply the original solvers and graders to the four new shared orders."""
import json
import sys
from . import fit,induce,judge
from .seek import POLICIES
from .records import ROOT,BUYERS,canonical,digest,require,read,archive,setup,path,receipt,commit_once


def exclusions():
    targets = read('goals')
    hashes = {}
    for pi in BUYERS+POLICIES:
        purchases = read('tapes-'+pi)
        hashes[pi] = digest(path('tapes-'+pi).read_bytes())
        for key,t in purchases.items():
            require(not any(w in targets[key]['x'] for w in t['data']['x']),
                    'rebuild common goals before application')
    result = dict(tapes=hashes,goals=digest(path('goals').read_bytes()),overlaps=0)
    commit_once(ROOT/'common.json',canonical(result)+b'\n')


def main(pi,stage):
    require(pi in POLICIES and stage in ('learned','identity','fit'),'phase')
    tag = stage+'-'+pi
    if path(tag).exists():
        read(tag)
        return
    purchases = read('tapes-'+pi)
    if stage=='fit':
        models = setup(tag,fit.init)
        archive(tag,lambda g,k:fit.row(purchases[g,k],models,tag))
    else:
        model = setup(tag,induce.init)
        training = json.loads((ROOT/'learning.json').read_bytes())
        prior = read('learned-'+pi) if stage=='identity' else None
        archive(tag,lambda g,k:induce.apply(purchases[g,k],model,training,
                                             prior[g,k] if prior else None))
    receipt(tag)


if __name__=='__main__':
    if len(sys.argv)==1:
        exclusions()
    else:
        pi = sys.argv[1]
        require(digest(path('tapes-'+pi).read_bytes())==
                json.loads((ROOT/'common.json').read_bytes())['tapes'][pi],'orders')
        main(pi,'fit')
        main(pi,'learned')
        main(pi,'identity')
        judge.main(pi)
        judge.main(pi,'learned')
