import json, sys
from cam_live.predict import lc as LC
def replay(path, recent=None, H=8):
    rows=[json.loads(x) for x in open(path)]
    g=LC.AuthorityGate(0.5,8)
    out=[]
    for k in sorted(set(r["obj"] for r in rows)):
        rr=[r for r in rows if r["obj"]==k]
        rew=[r["reward"] for r in rr]; j=next((i for i,r in enumerate(rr) if r["achieved"]),None)
        for t,r in enumerate(rr):
            G=LC.realised_return(t,rew,j,0.9,H)
            g.add(r["adv_pred"],r["v_hat"],G,f"o{k}")
        if recent:
            keep=[f"o{x}" for x in range(max(0,k-recent+1),k+1)]
            h=LC.AuthorityGate(0.5,8); h.rows=[x for x in g.rows if x[3] in keep]
            out.append((round(h.level(),2), None if h.corr() is None else round(h.corr(),2)))
        else:
            out.append((round(g.level(),2), None if g.corr() is None else round(g.corr(),2)))
    return out
for p in sys.argv[1:]:
    print(p.split("/")[-3:-1], replay(p), replay(p, 4))
