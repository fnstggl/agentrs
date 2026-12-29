"""Use the newly purchased answer to rescue promising previously refined programs."""
import torch


def rescue(candidates,previous,prob,forecast,reply,temp,selected):
    # Approximate sequential update on the evidence that arrived after the last
    # fit. The final selection will still refit from scratch, including this row.
    score=prob*(-(forecast-reply).square()/temp).exp()
    if score.sum()==0:
        score=prob
    mass=score.reshape(len(previous),-1).sum(1)
    order=mass.argsort(descending=True).tolist()
    # Reserve at most a quarter of capacity. Always include the old incumbent.
    cap=max(1,len(candidates)//4)
    saved=[selected]
    for i in order:
        if len(saved)>=cap:
            break
        if previous[i]!=selected and mass[i]>0:
            saved.append(previous[i])
    # Keep original order whenever a rescued program already survives.
    missing=[j for j in saved if j not in candidates]
    out=list(candidates)
    slots=[i for i,k in enumerate(out) if k not in saved]
    for j,i in zip(missing,reversed(slots)):
        out[i]=j
    return out
