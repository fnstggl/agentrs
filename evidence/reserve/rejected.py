"""Recover rejected late offers by deterministic prefix execution, charged as audit."""
from .records import read,require,digest,measure,archive,FIRST
from .late import candidate


def restore(t,c,trial):
    x,y = t['x'],t['y']
    edits = dict(actual=(x,y),repeat=(x[:16]*2,y[:16]*2),
                 idle=(x[:16]+[[0]*14 for _ in range(16)],y[:16]+c['neutral']),
                 paired=(x,y[:24]+c['twin']))
    known = {digest(a['raw'].encode()) for a in trial['arms'].values()}
    nodes = {}
    for tag,(u,v) in edits.items():
        for w in trial['trace'][tag]:
            key = w['candidate']
            if key not in known and key not in nodes:
                n = w['n']
                g,info = candidate(u[:n],v[:n],t['g']-FIRST)
                require(all(w[k]==val for k,val in info.items()),'rejected candidate')
                require(digest(g['raw'].encode())==key,'program')
                nodes[key] = g['raw']
    return nodes


if __name__=='__main__':
    data = [read(t+'-late') for t in ('tapes','twins','revision')]
    def unit(g,k):
        nodes,cost = measure(restore,*(d[g,k] for d in data))
        return dict(g=g,k=k,nodes=nodes,cost=cost,actions=0)
    archive('rejected-late',unit)
