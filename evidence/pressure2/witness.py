"""Construct using only two saved, incorrect programs. Diagnostic, no fitting."""
import json
from lab.placement_witness import challenge
from lab.pressure_lag import fixture
from lab.pressure_check import independent
def diagnostics(model,b,x,y):
    # Label-invariant definition: the two models agree on all observed outputs.
    out=[]
    for r in challenge(model):
        alt=[model[0],r['to'],model[2]]
        r['errors_on_past']=sum(a!=v for w,z in zip(x,y) for a,v in zip(independent(b,alt,w),z))
        r['forecasts']=[independent(b,m,r['word']) for m in (model,alt)]
        assert r['forecasts'][0][:-1]==r['forecasts'][1][:-1]
        assert r['forecasts'][0][-1]!=r['forecasts'][1][-1]
        out.append(r)
    return out
if __name__=='__main__':
    from lab.pressure_lag import setup
    d=json.load(open('pressure2/main/319420.json'))['jobs']
    for k in ('retry','lag'):
        b,fn,_,_=fixture(319420,k)
        extra,labels,*_=d[k]['arms']['live']
        x=setup(319420)+extra
        y=[[int(z) for z in labels[j:j+32]] for j in range(0,len(labels),32)]
        plans=diagnostics(d[k]['programs']['live'],b,x,y)
        print(k,json.dumps(plans))
        # Existing observer witness only. No new measurements.
        print('observer shortest failure',d[k]['grades']['live']['16'][2])
        ambiguous=[a for a in plans if a['errors_on_past']==0]
        assert len(ambiguous)==1
        selected=d[k]['programs']['live']
        alt=selected[0],ambiguous[0]['to'],selected[2]
        w=d[k]['grades']['live']['16'][2]
        print('on previously recorded failure',independent(b,selected,w),independent(b,alt,w),'host replay',fn(w))
