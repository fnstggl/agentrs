"""Test whether simulating candidate openings can lift the exact recovery ceiling.
All preparation precedes the recipient. No target labels or instance identifiers.
"""
import time,sys,resource,json
import numpy as np
from .rack_edit import Search, practice, offers
from .rack_run import source, KINDS, stream, one
from .graph import check


def design(s,lengths,rng):
    # Predict the partitions induced by new opening commands on prior draws.
    # Broad family, including interactions never used by the host.
    H=np.column_stack((rng.integers(1,s.m,(3072,2)),np.zeros(3072,int)))
    h=np.concatenate([H,s.lib])
    codes=np.zeros(len(h),int)
    plan=[]
    scores=[]
    for L in lengths:
        # Vary command mix to let effects propagate, without longer journeys.
        words=[]
        for bias in range(7):
            vocab=list(range(4))+s.keys*bias
            words.extend(map(tuple,rng.choice(vocab,(16,L)).tolist()))
        pred=s.preds(h,words)
        group=np.unique(codes,return_inverse=True)[1]
        # Probability two hypotheses remain indistinguishable.
        corr=np.zeros(len(words))
        for j in np.unique(group):
            a=group==j
            ones=pred[:,a].sum(1)
            corr+=ones**2+(a.sum()-ones)**2
        best=int(corr.argmin())
        codes=codes*2+pred[best]
        scores.append(float(corr[best]/len(h)**2))
        plan.append(words[best])
    return plan,scores


class Prefix:
    """Index public predictions, shared by every solver including restart.
    The prior tables have no dependency on recipient replies.
    """
    def __init__(self,s,plan):
        x=np.arange(s.m)
        self.H=np.concatenate([s.cross(x,x),s.lib[s.lib[:,2]!=0]])
        self.plan=plan
        self.bits=np.packbits(s.preds(self.H,plan),axis=0)[0]

    def engine(self,raw):
        cache=self
        class Indexed(Search):
            def start(self,rows):
                check([w for w,y in rows[:8]]==cache.plan)
                key=int(np.packbits([y for w,y in rows[:8]])[0])
                h=cache.H[cache.bits==key]
                for w,y in rows[8:]:
                    h=h[self.preds(h,[w])[0]==y]
                return h
        return Indexed(raw)


def run(h,output):
    t=time.process_time()
    raw,cal=source(h)
    s=Search(raw)
    model,blind=practice(s,stream(h,0,5))
    def emit(f,r):
        print(json.dumps(r,separators=(',',':')),file=f,flush=True)
    with open(output+'/old/'+str(h)+'.jsonl','x') as orig,open(output+'/new/'+str(h)+'.jsonl','x') as new:
        starts=[]
        for j in range(3):
            rng=stream(h,j,2)
            a=[w for side in (0,1) for w in offers(rng,s.keys,4,side)]
            b,score=design(s,list(map(len,a)),stream(h,j,9))
            starts.append((a,b,score))
        for pos,f in enumerate([orig,new]):
            pt=time.process_time()
            old=s.work
            db=[Prefix(s,p[pos]) for p in starts]
            emit(f,dict(h=h,raw=raw,source=cal,blind=blind,train=list(model.w.items()),
                     plans=[p[pos] for p in starts],scores=[p[2] for p in starts],
                     index_steps=s.work-old,index_s=time.process_time()-pt,
                     bytes=sum(d.H.nbytes+d.bits.nbytes for d in db)))
            for j,d in enumerate(db):
                for kind in KINDS:
                    for live in (True,False):
                        emit(f,one(h,j,kind,raw,model,blind,live,d.plan,d.engine))
        for f in (orig,new):
            emit(f,dict(combined_s=time.process_time()-t,practice_steps=s.work,
                        rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


if __name__=='__main__':
    run(int(sys.argv[1]),sys.argv[2])
