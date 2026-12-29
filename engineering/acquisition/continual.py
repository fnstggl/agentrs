"""Continual map discovery with no task family tags, boundary or scoring feedback.
After each episode, keep only 16 revealed interactions. Learn a candidate on each
non-overlapping block of 16 episodes. Score new proposals exclusively on FUTURE
probes. Allow a previously retired candidate to regain weight.
"""
import json, sys, time
from pathlib import Path
import numpy as np
from binding import Agent,CLASSES,SYMBOLS,INPUTS,CELLS,FORWARD,REVERSE,fit,normalize
from binding_run import sample
from study import scores

class Library:
    def __init__(self,seed):
        self.seed=seed
        self.tables=[None]
        self.w=np.ones(1)
        self.batch=[]
        self.steps=0

    def commit(self,observed,logs):
        x,y=observed
        # Forward algorithm for a switching prior with a persistent fallback.
        # Only revealed action outcomes contribute. Fresh has no fixed table.
        z=self.w*np.exp(logs-logs.max())
        self.w=.90*normalize(z)+.06/len(z)
        self.w[0]+=.04
        self.batch.append((x.copy(),y.copy()))
        self.steps+=1
        if len(self.batch)==16:
            a,b=zip(*self.batch)
            table,_=fit(np.stack(a),np.stack(b),self.seed+self.steps,restarts=3)
            self.tables.append(table)
            self.w=np.r_[.8*self.w,.2]
            self.batch.clear()

    def start(self,x,arm):
        if arm=='none' or len(self.tables)==1: ids,w=[0],[1.]
        elif arm=='first': ids,w=[0,1],[.35,.65]
        elif arm=='recent': ids,w=[0,len(self.tables)-1],[.35,.65]
        elif arm=='flat': ids,w=range(len(self.tables)),[.35]+[.65/(len(self.tables)-1)]*(len(self.tables)-1)
        else: ids,w=range(len(self.tables)),self.w
        return [Agent(x,self.tables[j],float(j!=0)) for j in ids],np.asarray(w)

def draw(seed):
    rng=np.random.default_rng(seed)
    o=rng.permutation(len(FORWARD))
    source=np.r_[FORWARD[o[:18]],REVERSE[o[:18]]]
    target=np.r_[FORWARD[o[18:]],REVERSE[o[18:]]]
    systems=rng.integers(CLASSES,size=(3,CELLS))
    # Irregular, unannounced change points. The learner is never passed the name.
    for j,(name,length) in enumerate([('A',43),('B',50),('return_A',33),('C',52),('independent',32)]):
        for i in range(length):
            f=systems[[0,1,0,2,0][j]] if j<4 else rng.integers(CLASSES,size=CELLS)
            # One practice task and one separate held-out assignment per time.
            x,y,_=sample(rng,1,source,f,16)
            u,v,_=sample(rng,1,target,f,40)
            yield name,i,x[0],y[0],u[0],v[0]

def mixture(agents,w,idx):
    return np.sum([a.forecast(idx)*p for a,p in zip(agents,w)],axis=0)

def evaluate(lib,u,answers,arm):
    # Caller supplies exactly the first eight labels. Evaluation never writes.
    agents,w=lib.start(u,arm)
    target=np.arange(8,40)
    for i,y in enumerate(answers):
        p=np.array([a.forecast([i])[0,y] for a in agents])
        w=normalize(w*p)
        for a in agents: a.see(i,int(y))
    return mixture(agents,w,target)

def run(seed):
    start=time.process_time()
    lib=Library(seed+651)
    out=[]
    for name,i,x,y,u,v in draw(seed):
        row={'phase':name,'i':i,'t':lib.steps,'size':len(lib.tables)-1}
        for arm in ('none','first','recent','flat','stream'):
            pr=evaluate(lib,u,v[:8],arm)
            row[arm]=round(scores(pr,v[8:])[0],7)
        row['prior_fresh']=float(lib.w[0])
        out.append(row)
        agents,w=lib.start(x,'stream')
        logs=np.zeros(len(w))
        for j,answer in enumerate(y):
            for k,a in enumerate(agents):
                logs[k]+=np.log(a.forecast([j])[0,answer])
                a.see(j,int(answer))
        lib.commit((x,y),logs)
    return {'seed':seed,'cpu':time.process_time()-start,'rows':out}

if __name__=='__main__':
    Path(sys.argv[2]).write_text(json.dumps(run(int(sys.argv[1])))+'\n')
