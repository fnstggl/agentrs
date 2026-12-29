"""Post-lock exact replays at the first purchase on both tails of the choice effect."""
from credit_trial import *
from audit_credit import records


def explore(mem,bank,axis,x,y,rec,name):
    # The first purchased measurement is the only thing crossed.
    j=rec[name]['ids'][0]
    p=F.Explore(axis,carry=True,routing=Repair(mem,True),exporter=Quantiles(),
                inquire=Ask('product'),force=(j,),evidence_rule=credit.EvidenceRule(weights()),
                final_refresh=False)
    out={}
    for tag,rule in [('learned',p.evidence_rule),('original',None)]:
        h=host(x,y)
        obj,tr,info=r.E.research_episode(bank,h,1,None,policy=replace(p,evidence_rule=rule))
        assert tr[0]['row']==j and info['fits']==140096 and h.y[-1]==y[8+j]
        def grade9(o):
            pred=r.E.deploy(o,A.Host(h.X.clone(),h.y.clone(),x[:0],None),None,None,x[56:])
            return float((pred-y[56:]).square().mean())
        frozen=grade9(tr[0]['before'])
        normal=grade9(obj)
        if tag=='learned':
            assert normal==rec[name]['loss'][1]
            assert tr[0]['forecast']==rec[name]['trace'][0][0]
        if tag=='original' and name=='same':
            assert normal==rec['original']['loss'][1]
        # Discard the first shortlist and do a new search at nine.
        cold=A.Host(h.X.clone(),h.y.clone(),h.offers.clone(),None)
        fresh,t,s=r.E.research_episode(bank,cold,0,None,policy=replace(p,evidence_rule=rule,force=(),carry=False))
        assert not t and s['fits']==136096
        out[tag]=dict(held=frozen,normal=normal,reopen=grade9(fresh),forecast=tr[0]['alternative'],
                      answer=float(h.y[-1]))
    return dict(offer=j,**out)


def compare(data):
    start=time.process_time()
    ranks=sorted((row['learned']['loss'][1]-row['same']['loss'][1],i,j)
                 for i,h in enumerate(data) for j,row in enumerate(h['rows'])
                 if row['learned']['ids'][0]!=row['same']['ids'][0])
    tail=ranks[-4:]+ranks[:4]
    out=[]
    for d,i,j in tail:
        bank,axis=load(CACHE,ORIGIN,i)
        tasks,targets,_=worlds(ORIGIN,i)
        mem=Motifs.empty()
        for x,y in tasks:
            mem,_=mem.observe(bank,x,y)
        rec=data[i]['rows'][j]
        results={k:explore(mem,bank,axis,*targets[j],rec,k) for k in ['learned','same']}
        out.append(dict(i=i,j=j,initial=rec['learned']['loss'][0],gap=d,arms=results))
    return dict(measured=out,eligible=len(ranks),cpu=time.process_time()-start,
                practice_fits=len(tail)*8*26880,search_fits=len(tail)*4*(140096+136096),
                refits=len(tail)*4*3*8,purchases=len(tail)*4)


if __name__=='__main__':
    print(json.dumps(compare(records()),indent=1,allow_nan=False))
