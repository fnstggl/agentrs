"""Separate process from recipient fitting. Redo each bind without shared solver objects."""
from .receive import NEXT,cold,check_gate
from .grade import assess
from .records import read,archive,require,digest,measure,eligible,canonical


def rerun(t,packet):
    x,y,roles = t['x'],t['y'],t['binding']
    early,_ = cold(x[:3],y[:3],roles)
    scratch,_ = cold(x,y,roles)
    graph,bound,info = check_gate(bytes.fromhex(packet),x,y,roles,early,scratch)
    return early,scratch,graph,bound,info


def unit(g,k):
    t = tapes[g,k]
    f = models[g,k]
    r = judged[g,k]
    out = {}
    for name,p in packets[g,k]['packets'].items():
        result,fee = measure(rerun,t,p['data'])
        early,scratch,graph,raw,info = result
        key = name+'-restored'
        require(early['raw']==f['early']['raw'] and
                scratch['raw']==f['arms']['none']['raw']==f['arms']['deleted']['raw'],'cold receiver')
        for field,v in info.items():
            require(f['selection'][key][field]==v,'rebind')
        require(graph['raw']==f['arms'][key]['raw']==f['arms'][name+'-intact']['raw']
                and raw['raw']==f['arms'][key+'-always']['raw'],'recovered packet')
        graded = {}
        for tag,selected in [('deleted',scratch),(key,graph),(key+'-always',raw)]:
            z,cost = measure(assess,selected['raw'],t['x'],t['y'],goals[g,k],
                             eligible(fee) and eligible(t['cost'],10))
            expected = {j:v for j,v in r['arms'][tag].items() if j!='cost'}
            require(canonical(z)==canonical(expected),'prediction equality')
            graded[tag] = dict(cost=cost,sha=digest(canonical(z)),q=z['q'])
        out[name] = dict(audit=info,cost=fee,judged=graded)
    return dict(g=g,k=k,sha=t['sha'],result=out,actions=0)


if __name__=='__main__':
    tapes,models,judged,goals,packets = [read(v,NEXT) for v in
        ('recipient-orders','recipient-fit','recipient-results','recipient-goals','messages')]
    archive('recipient-restore',unit,first=NEXT)
