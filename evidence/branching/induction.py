"""Learn an edit value from forced parent/child interventions on practice only."""
import random
import numpy as np
from grammar import splice,original,mutate,embed,distance,geometry,export,head

class Search:
    def __init__(self,x,seed,model=None,mode='learned',motifs=()):
        self.motifs=motifs
        self.x=x
        self.d=x.shape[1]
        self.rng=random.Random(seed)
        self.model=model
        self.mode=mode
        self.root=original(self.d)
        self.live=[self.root]
        self.memory={}
        self.cost={'attempts':0,'rejects':0,'embeds':0,'scored':0,'features':0}
        self.logs=[]
        sq=((x[:,None]-x[None,:])**2).sum(2)
        self.near=np.argsort(sq,axis=1,kind='stable')[:,1:5]

    def study(self,c,idx,y):
        if c not in self.memory:
            self.memory[c]=embed(c,self.x)
            self.cost['embeds']+=len(self.x)
        z=self.memory[c]
        center=geometry(z,idx,y)
        d=distance(z,center).astype(float)
        slot=d.argmin(1)
        pred=head(slot,idx,y)[slot]
        parts=np.partition(d,1,axis=1)
        margin=(parts[:,1]-parts[:,0])/(1+parts[:,1]+parts[:,0])
        freq=np.bincount(slot,minlength=3)/len(z)
        coherence=(slot[:,None]==slot[self.near]).mean(1)
        count=np.bincount(slot[idx]*3+y,minlength=9).reshape(3,3)
        # Leave one paid point out of the readout. The graph itself saw it.
        leave=(count[slot[idx]]-np.eye(3,dtype=int)[y]).argmax(1)
        norm=((z-z.mean(0))**2).mean()
        radius=d.min(1)/(1+norm*z.shape[1]/16)
        self.cost['scored']+=len(z)
        self.cost['features']+=int(len(z)*z.shape[1]*3)
        obs=[len(idx)/32, len(c.terms)/9,len(c.use)/self.d,(pred[idx]==y).mean(),
             (leave==y).mean(),margin[idx].mean(),margin.mean(),margin.std(),margin.min(),
             coherence.mean(),coherence[idx].mean(),freq.min(),freq.max(),
             radius.mean(),radius.std(),radius[idx].mean(),count.sum(1).min()/len(idx),
             np.mean(pred==pred[self.near].T),np.mean(slot!=slot[0])]
        return np.array(obs),pred,slot

    def generation(self,idx,y,width=24):
        parents=list(self.live)
        cache={c:self.study(c,idx,y) for c in parents}
        trials=[]
        for _ in range(width):
            self.cost['attempts']+=1
            p=self.rng.choice(parents)
            if self.motifs and self.cost['attempts']%3==0:
                c=splice(p,self.d,self.rng,self.rng.choice(self.motifs))
            else:c=mutate(p,self.d,self.rng)
            if c is None or c in cache:
                self.cost['rejects']+=1
                continue
            cache[c]=self.study(c,idx,y)
            trials.append((p,c))
        return cache,trials

    def advance(self,idx,y,width=24,keep=6):
        cache,trials=self.generation(idx,y,width)
        codes=list(cache)
        features=np.stack([cache[c][0] for c in codes])
        if self.mode=='learned':
            scores=self.model.predict(features)
        elif self.mode=='plain':
            scores=features[:,3]+.20*features[:,9]+.1*features[:,6]-.025*features[:,1]
        elif self.mode=='random':
            scores=np.array([self.rng.random() for c in codes])
        else:raise ValueError('mode')
        order=np.argsort(-scores,kind='stable')
        # Keep candidates with novel partitions on unpaid covariates.
        seen=set()
        best=[]
        for i in order:
            pred=cache[codes[i]][1].tobytes()
            if pred not in seen:
                seen.add(pred)
                best.append(codes[i])
            if len(best)>=keep:break
        self.live=best
        self.logs.append(dict(n=len(idx),leader=best[0].serial(),survived=len(best),proposed=len(trials)))
        return np.stack([cache[c][1] for c in best])
    def graph(self,idx,y):
        c=self.live[0]
        return export(c,self.memory[c],idx,y,self.d)
