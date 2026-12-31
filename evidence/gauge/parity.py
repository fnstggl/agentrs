"""Interruption after the first optimizer checkpoint. No additional purchase."""
from .train import run
from .records import canonical,digest,path,pack,commit_once,require


def stable(rows):
    return digest(canonical([{k:v for k,v in z.items() if k!='cost'} for z in rows]))


if __name__=='__main__':
    original=run(0,'live',2,'_continuous')
    from .train import ROOT
    if not (ROOT/'live_paused-0'/'progress.pt').exists():
        run(0,'live',1,'_paused')
    resumed=run(0,'live',2,'_paused')
    require(stable(original)==stable(resumed),'steps')
    commit_once(path('parity'),pack(dict(seal=stable(original),weights=[z['weight'] for z in resumed],
        actions=0,bills=[[z['cost'] for z in branch] for branch in (original,resumed)])))
