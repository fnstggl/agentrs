"""One-way checkpointing. No held labels until scoring."""
import json
import numpy as np
from collections import Counter
from time import process_time_ns
from induction import Search
from grammar import original,export,head,apply
from screen import grade,h,run,reconstruct
from fit import decide
from tables import load

class Stream(Search):
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw)
        self.birth={}
        self.old={}
        self.predicted={}
        self.record=[]
        self.winners=set()
        self.tallies=Counter()
        self.bill=Counter()
        self.elapsed=0

    def generation(self,idx,y,width=24):
        pool,trials=super().generation(idx,y,width)
        self.offers=list(pool)
        for c in pool:self.birth.setdefault(c,len(idx))
        return pool,trials

    def prior(self,idx,y,code):
        z=self.memory[code]
        g=export(code,z,idx,y,self.d)
        slots=apply(g,self.x)
        return head(slots,idx,y)[slots]

    def commit(self,idx,y):
        start=process_time_ns()
        self.winners.update(self.live)
        self.predicted={c:self.prior(idx,y,c) for c in self.birth}
        self.record.append(h([[c.serial(),pred.tolist()] for c,pred in self.predicted.items()]))
        self.bill['committed']+=len(self.birth)
        self.elapsed+=process_time_ns()-start

    def receive(self,i,y):
        start=process_time_ns()
        baseline=self.predicted[self.root][i]==y
        for c,p in self.predicted.items():
            self.tallies[c]+=int(p[i]==y)-int(baseline)
        self.elapsed+=process_time_ns()-start

    def select(self,idx,y,bank,tallies):
        start=process_time_ns()
        values=self.model.predict(np.array([self.study(c,idx,y)[0] for c in bank]))
        self.bill['final_scores']+=len(bank)
        score=values+np.array([tallies[c] for c in bank])/8
        best=bank[int(np.argmax(score))]
        self.elapsed+=process_time_ns()-start
        return best

    def reset_scores(self,idx,y,bank):
        start=process_time_ns()
        cnt=Counter()
        for n in (8,10,12,14):
            raw=self.prior(idx[:n],y[:n],self.root)
            q=idx[n:n+2]
            base=int((raw[q]==y[n:n+2]).sum())
            for c in bank:
                p=self.prior(idx[:n],y[:n],c)
                cnt[c]+=int((p[q]==y[n:n+2]).sum())-base
            self.bill['retrospective']+=len(bank)+1
        self.bill['retrospective_ns']+=process_time_ns()-start
        return cnt

def active(x,labels,seed,model,motifs,buyers,mode):
    start=process_time_ns()
    idx=list(range(8))
    asked=[]
    s=Stream(x,seed,model,motifs=motifs)
    stopped=False
    for cap in (8,10,12,14,16):
        ix=np.array(idx)
        assert len(idx)==cap==len(set(idx))
        s.advance(ix,labels[ix])
        s.commit(ix,labels[ix])
        if cap==16:break
        for j in range(2):
            old=np.array(idx)
            pred=np.stack([s.prior(old,labels[old],c) for c in s.live])
            logits=None
            price=0
            if mode=='fixed' or stopped:
                selected=None
            elif mode=='coverage':
                z=((x[:,None]-x[old][None,:])**2).sum(2).min(1)
                z[old]=-1
                selected=int(z.argmax())
            else:
                selected,logits=decide(buyers[int(mode=='blind')],pred,x,old,mode=='blind')
                if selected is not None: price=1
            pre=json.dumps(dict(request=selected,price=price,forecast=pred.tolist(),
                                parents=[c.serial() for c in s.live],values=logits,previous_stop=stopped))
            if selected is None:
                stopped=True
                selected=next(i for i in range(len(x)) if i not in idx)
            assert selected not in idx
            response=int(labels[selected])
            s.receive(selected,response)
            idx.append(selected)
            asked.append([h(json.loads(pre)),selected,response,pre])
    end=process_time_ns()
    bank=list(s.birth)
    best=s.select(ix,labels[ix],bank,s.tallies)
    obj=s.graph(ix,labels[ix])
    def frozen(c):return export(c,s.memory[c],ix,labels[ix],x.shape[1])
    out={'original':obj,'online':frozen(best)}
    chosen=s.select(ix,labels[ix],bank,Counter())
    out['no_credit']=frozen(chosen)
    cnt=s.reset_scores(ix,labels[ix],bank)
    retrospective=s.select(ix,labels[ix],bank,cnt)
    out['refit_history']=frozen(retrospective)
    idx.extend([i for i in range(len(x)) if i not in idx][:16])
    idx=np.array(idx)
    # Retain the full unlabeled pool in original order for equal geometry.
    for rival in ('pool','late','plain','raw','late_raw'):
        n=32 if rival.startswith('late') else 16
        if rival.endswith('raw'):
            c=original(x.shape[1])
            graph=export(c,x,idx[:n],labels[idx[:n]],x.shape[1])
        else:
            fresh=Search(x,seed,model,'plain' if rival=='plain' else 'learned',motifs=motifs)
            for size in ([8,10,12,14,16] if rival=='plain' else [n]*5):
                it=idx[:size]
                fresh.advance(it,labels[it])
            graph=fresh.graph(idx[:n],labels[idx[:n]])
            s.bill[rival+'_attempts']=fresh.cost['attempts']
            s.bill[rival+'_rejected']=fresh.cost['rejects']
        out[rival]=graph
    out['diagnostic_centers']=export(best,s.memory[best],idx,labels[idx],x.shape[1])
    return s,dict(idx=idx.tolist(),asks=asked,rounds=s.logs,bill=s.bill,cost=s.cost,bank=len(bank),
          archive=s.record,chosen=[s.birth[best],s.tallies[best]],base_with_archive_ns=end-start,
          archive_and_selection_ns=s.elapsed,all_ns=process_time_ns()-start),out

def assess(name,seed,model,motifs,buyers,expected):
    x,y,q,t=load(name,seed)
    for mode in ('fixed','trained','blind','coverage'):
        s,meta,graphs=active(x,y,seed,model,motifs,buyers,mode)
        idx=np.array(meta['idx'])
        if mode=='fixed':
            assert json.loads(json.dumps(meta['rounds']))==expected['outputs']['live']['logs']
            for a,b in [('original','live'),('pool','pool'),('late','late'),('plain','plain')]:
                assert h(graphs[a])==h(expected['outputs'][b]['g'])
        results={}
        for arm,g in graphs.items():
            z={'g':g}
            for n in ([32] if arm.startswith('late') or arm=='diagnostic_centers' else [16,32]):
                z[str(n)]=grade(g,x,y,q,t,idx[:n])
            results[arm]=z
        # Diagnostic only. No communication back into selection.
        if mode=='fixed':
            outcomes=[]
            for c,birth in s.birth.items():
                g=export(c,s.memory[c],idx[:16],y[idx[:16]],s.d)
                part=apply(g,x)
                f=head(part,idx[:16],y[idx[:16]])
                correct=int((f[apply(g,q)]==t).sum())
                outcomes.append([birth,c in s.winners,c in s.offers,c in s.live,correct])
            meta['hindsight']=outcomes
        yield dict(name=name,seed=seed,total=len(t),mode=mode,outputs=results,**meta)

if __name__=='__main__':
    prior={}
    for line in open('passive.jsonl'):
        row=json.loads(line)
        if 'seed' in row:prior[row['name'],row['seed']]=row
    model,motifs,buyers,ns=reconstruct()
    print(json.dumps(dict(practice=ns)),flush=True)
    for (name,seed),expected in prior.items():
        for row in assess(name,seed,model,motifs,buyers,expected):
            print(json.dumps(row,separators=(',',':')),flush=True)
