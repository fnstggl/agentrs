"""Second arithmetic check and corrupted-input tests for the panel."""
from statistics import mean
from copy import deepcopy
from audit_inverse import BASE,read,validate,report,arms,json,np

def main():
    X=read()
    S=json.loads((BASE/'inverse_results.json').read_text())
    if json.loads(json.dumps(report(X),allow_nan=False))!=S: raise ValueError("report")
    err=[]
    def loss(t,k,m):
        if k=='old': return t['old'][m]
        if k=='locked': return t['out']['live']['rows'][m]['locked']
        return t['out'][k]['rows'][m]['loss']
    for k in arms+['old','locked']:
        for m in range(3):
            avg=mean(loss(t,k,m) for h in X for t in h['tests'])
            err.append(abs(avg-S['overall']['means'][k][m]))
            if k=='live': continue
            d=[mean(loss(t,k,m)-loss(t,'live',m) for t in h['tests']) for h in X]
            v=S['overall']['gains'][k][m]
            err.extend([abs(mean(d)-v['mean']),abs(mean(sorted(d)[:-1])-v['omit_best'])])
            if sum(x>0 for x in d)!=v['wins']: raise ValueError(k)
    if max(err)>1e-12: raise ValueError(err)
    for j in range(8):
        bad=deepcopy(X); t=bad[4]['tests'][1]
        if j==0: bad[-1]=bad[-2]
        if j==1: t['live']['fits']-=1
        if j==2: t['out'].pop('repeat')
        if j==3: t['out']['swapped']['rows'][0]['loss']=float('nan')
        if j==4: t['out']['live']['rows'][0]['locked']+=.1
        if j==5: t['out']['live']['rows'][2]['ids'][0]=576
        if j==6: t['simple']['trace'][0]['knots']=1
        if j==7: t['repeat']['trace'][1]['ids'][2]+=1
        try: validate(bad)
        except ValueError: continue
        raise ValueError(f"accepted mutant {j}")
    print(json.dumps(dict(max_error=max(err),rejected=8)))
if __name__=='__main__': main()
