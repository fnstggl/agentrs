"""Cold and online fits to the same public evidence, including exact replay."""
import json
import sys
from .interface import history
from .synthesis import ARMS,EDITS,GROUPS,Workspace,export
from .records import (BUYERS,ROOT,archive,canonical,digest,eligible,measure,path,
                      read,receipt,require,setup)


def init():
    model = Workspace()
    return model,model.stats()


def once(model,x,y,priors,arm):
    j,info = model.choose(x,y,priors,arm,arm=='live')
    return dict(export(j,'intact'),info=info)


def select(model,x,y,priors):
    prefix = digest(canonical([x,y]))
    arms = {}
    for arm in ARMS:
        rec,cost = measure(once,model,x,y,priors,arm)
        arms[arm] = dict(rec,cost=cost,within=eligible(cost),prefix=prefix)
    orig = arms['live']
    idx = orig['info']['index']
    for edit in EDITS:
        item,cost = measure(export,idx,'intact' if edit=='restore' else edit)
        within = eligible(cost) and orig['within'] and cost['cpu']+orig['cost']['cpu']<=10
        arms[edit] = dict(item,info=dict(index=idx,base=orig['hash']),prefix=prefix,
                          cost=cost,within=within)
    require(arms['restore']['raw']==orig['raw'],'restoration')
    return arms


def apply(t,model,training,replay=None):
    x,y = t['data']['x'],t['data']['y']
    history(x,y)
    require(digest(canonical([x,y]))==t['sha'],'purchase tape')
    p = training[t['g']-340200]
    require(p['h']==t['g']-340200 and p['groups']==GROUPS,'practice')
    row = dict(g=t['g'],k=t['k'],sha=t['sha'],practice=digest(canonical(p)))
    if replay is None:
        a = select(model,x[:16],y[:16],p['priors'])
        b = select(model,x,y,p['priors'])
        require(a['live']['info']['forecasts']==b['live']['info']['forecasts'][:16],'future')
        row['arms'] = {arm:{'16':a[arm],'32':b[arm]} for arm in a}
    else:
        require(all(replay[k]==v for k,v in row.items()),'replay input')
        checks = {}
        for n in (16,32):
            rec,cost = measure(once,model,x[:n],y[:n],p['priors'],'live')
            cand = replay['arms']['live'][str(n)]
            require(all(canonical(cand[k])==canonical(v) for k,v in rec.items()),'reproduction')
            checks[str(n)] = dict(cost=cost,digest=digest(canonical(rec)),hash=rec['hash'])
        row['checks'] = checks
    return row


def main(b,audit=False,stop=0):
    require(b in BUYERS,'buyer')
    tag = ('identity-' if audit else 'learned-')+b
    if path(tag).exists():
        read(tag)
        return
    t = read('tapes-'+b)
    replay = read('learned-'+b) if audit else None
    practice = json.loads((ROOT/'learning.json').read_bytes())
    model = setup(tag,init)
    archive(tag,lambda g,k:apply(t[g,k],model,practice,replay[g,k] if audit else None),stop)
    if path(tag).exists():
        receipt(tag)


if __name__=='__main__':
    main(sys.argv[1],sys.argv[2:3]==['audit'],int(sys.argv[3]) if len(sys.argv)>3 else 0)
