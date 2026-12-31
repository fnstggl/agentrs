"""Export only a stripped write fragment. Audit arms are separate from decision code."""
import sys
from .recipient import START
from .records import (read,archive,measure,require,total,digest,canonical)
from . import receive as r

METHODS=('intact','empty','delete','restore','wrong','mislead','known')


def fragment(v,mode):
    if mode=='empty':
        return r.ABSENT
    z=r.strip(v)
    if mode=='delete':
        return r.ABSENT
    if mode=='restore':
        return r.restore(r.ABSENT,z)
    if mode=='wrong':
        return r.wrong(z)
    return z


def unit(t,donors):
    from . import host,recipient
    g,k=t['g'],t['k']
    require(t['sha']==digest(canonical([t['x'],t['y']])),'recipient')
    arms={}
    for mode in METHODS:
        donor_key='Undo' if k=='Hold' else 'Hold'
        donor=donors[g-1000,donor_key if mode=='mislead' else k]['arms']['live']
        spec=host.reference(recipient.device(g,k)) if mode=='known' else donor['spec']
        packet,encode=measure(fragment,spec,mode)
        value,fit=measure(r.receive,t['x'],t['y'],packet)
        origin=None if mode in ('empty','known') else donor['sha']
        arms[mode]=dict(value,cost=total(fit,encode),transmit=encode,fit=fit,
                        origin=origin,discovery=donor['cost'] if origin else None)
    for a,b in (('intact','restore'),('empty','delete')):
        require(arms[a]['raw']==arms[b]['raw'] and arms[a]['work']==arms[b]['work'],'restoration')
    return dict(g=g,k=k,sha=t['sha'],arms=arms)


if __name__=='__main__':
    tapes=read('buy-recipient',START)
    for name in sys.argv[1:]:
        donors=read('mix-'+name)
        archive('send-'+name,lambda g,k:unit(tapes[g,k],donors),start=START)
