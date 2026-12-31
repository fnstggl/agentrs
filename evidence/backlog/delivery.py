"""Fresh 16-order sign for every delivered fragment including empty and restored."""
import sys
from . import grade,recipient
from .records import archive,read,measure,require,digest
from .recipient import START


def deploy(t,r):
    require(t['sha']==r['sha'],'tape')
    goal=recipient.goals(t['g'],t['k'])
    arms={name:{'16':grade.one(t,v,16,goal)} for name,v in r['arms'].items()}
    for a,b in (('intact','restore'),('empty','delete')):
        for key in ('feature','prediction','artifact','head','error','q'):
            require(arms[a]['16'][key]==arms[b]['16'][key],'consumer restoration')
    return dict(g=t['g'],k=t['k'],sha=t['sha'],arms=arms,
                goals=[digest(v.astype('i1').tobytes()) for v in goal])


def unit(t,r):
    a,c=measure(deploy,t,r)
    return dict(a,cost=c)


if __name__=='__main__':
    tapes=read('buy-recipient',START)
    for name in sys.argv[1:]:
        fitted=read('send-'+name,START)
        archive('grade-send-'+name,lambda g,k:unit(tapes[g,k],fitted[g,k]),start=START)
