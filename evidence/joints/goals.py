"""Generate the common unseen design pool after the four pilot purchases."""
from .records import BUYERS, read, archive, require, canonical, digest
from . import host


def pool(g,k,tapes):
    excluded_words = {tuple(w) for buyer in tapes.values()
                      for mode in host.LAWS for w in buyer[g,mode]['data']['x']}
    initial,x,excluded = host.goals(g,excluded_words)
    require(not any(tuple(w) in excluded_words for w in x),'overlap')
    env = host.world(g,k)
    return dict(g=g,k=k,initial=initial,x=x,excluded=excluded,
                truth=[host.rate(env,w) for w in x],digest=digest(canonical(x)),
                purchases=[buyer[g,law]['sha'] for buyer in tapes.values() for law in host.LAWS])


if __name__=='__main__':
    purchases = {b:read('tapes-'+b) for b in BUYERS}
    archive('goals',lambda g,k:pool(g,k,purchases))
