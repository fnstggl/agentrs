"""Offline falsification on recorded offers only. No acquisition, scoring or retuning.
Reconstruct both potential writer decisions before showing the actual answer.
The deployed policy used an approximate forecast. Never recredit it with these.
"""
import json,numpy as np
from sklearn.datasets import load_sample_images
from camera import table
from grow import Bank
from trial import choose
from practice import lesson,reg

def writer():
    features=[];target=[]
    for seed in range(600):
        b,y,s=lesson(seed)
        t=np.arange([8,10,12,14,15,16,24,32][seed%8])
        f,_,h=b.data(t,y[t])
        features.append(f)
        target.append((np.take_along_axis(h,s,axis=1)==y[72:]).mean(1))
    return reg(features,target,10,40)

def fork(b,critic,ids,prefix,a):
    assert a not in ids and len(ids)==len(prefix)
    tape=ids+[a]
    return [choose(b,tape,np.append(prefix,v),critic) for v in [0,1]]

def main():
    critic=writer()
    photos=load_sample_images().images
    q=[json.loads(s) for s in open('study.jsonl')][3:]
    assert len(q)==192
    for r in q:
        if r['policy']!='active' or r['law']!='hard':continue
        x,y,*_=table(photos[r['site']],r['seed'],1)
        bank=Bank(x[:72])
        rows=[]
        for i,(j,a,p,guess,adv,bv,pred,ba,ans,after) in enumerate(r['path'],8):
            ids=r['tape'][:i]
            plans=fork(bank,critic,ids,y[ids],a)
            assert plans[ans]==after
            rows.append(plans)
        print(json.dumps([r['site'],r['seed'],rows]),flush=True)

if __name__=='__main__':main()
