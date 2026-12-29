"""All intervals resample independent histories, preserving task pairs."""
import json,sys
import numpy as np


def read():
    panels=[]
    for j in range(4):
        panels.extend(json.loads(line) for line in open("word_panel%d.jsonl"%j))
    assert [r["i"] for r in panels]==list(range(24))
    return panels


def summarize(panels):
    rng=np.random.default_rng(61401)
    ix=rng.integers(len(panels),size=(10000,len(panels)))
    def ci(x):
        return np.round(np.r_[x.mean(),np.percentile(x[ix].mean(1),[2.5,97.5])],6).tolist()
    result={"budget":{k:np.mean([p[k] for p in panels]) for k in
                      ("practice","early","rejected","software","old","new","seconds","build")},
            "graphs":{k:float(np.mean([p["graphs"][k] for p in panels])) for k in panels[0]["graphs"]}}
    for kind in panels[0]["rows"]:
        rows=[r for p in panels for r in p["rows"][kind]]
        def col(k):
            return np.array([a[k] for a in rows]).reshape(len(panels),3).mean(1)
        means={k:round(float(col(k).mean()),6) for k,v in rows[0].items() if isinstance(v,(float,int))}
        pairs={}
        for key,controls in [
          ("live","eight replay fixed8 restart merge mixture single_read pair_read small_read few paired passive passive64 passive128 coverage blind matched_blind sever mixed"),
          ("live_goal","eight_goal blind_goal sever_goal coverage_goal passive_goal chance"),
          ("fresh","fresh8 blind_fresh sever_fresh"),
          ("mixed","live passive_merge merge64 merge128"),
          ("mixed_read","live"),
          ("coverage","passive")]:
            for baseline in controls.split():
                pairs[key+"-"+baseline]=ci(col(key)-col(baseline))
        pairs["retained"]=ci(col("retained"))
        if "new_lamps" in rows[0]:pairs["new_lamps"]=ci(col("new_lamps"))
        result[kind]=dict(mean=means,intervals=pairs,ops=np.bincount([r["op"] for r in rows],minlength=4).tolist(),
            started=sum(r["start"]>0 for r in rows))
    return result


if __name__=="__main__":
    print(json.dumps(summarize(read()),indent=1))
