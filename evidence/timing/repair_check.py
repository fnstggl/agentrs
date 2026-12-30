"""Re-run the deployed VM on unchanged observations, loading only programs
and paid points. Includes a specific cut to the added operand."""
from .run import sha,emit,convert,split
from .regrade import load,truth,eval_tree
from .reopen import revisit
import sys,json,subprocess
import numpy as np

def refit(jobs):
    return json.loads(subprocess.check_output([sys.executable,'-B','-m','timing.batch'],
                                               input=json.dumps(jobs),text=True))

def main(path):
    h,*data=load(path)
    records=[r for r in data if r['kind'] in ('keep','reverse','join','delay','nested')]
    if h['history']==7110: rows=load('timing/first_reopen.jsonl')
    else: rows=[revisit(r) for r in records]
    assert len(records)==len(rows)==10
    for n in ['16','32']:
        jobs={}
        for i,(r,q) in enumerate(zip(records,rows)):
            assert (r['seed'],r['kind'])==(q['seed'],q['kind'])
            seen=r['start']+r['buy']['live']['rows']+([] if n=='16' else r['later'])
            t=convert(q['graph'])
            raw=emit(t)
            assert sha(raw)==q['vm']
            jobs[str(i)]=[seen,raw]
            # Treat cut of unchanged fallback as no intervention.
            # In a new addition the silent term may be on either side.
            if q['via'] in ('residual','join'):
                idx=[j for j,_ in r['start']]
                left=eval_tree(t[1])[idx]
                right=eval_tree(t[2])[idx]
                arg=2 if q['via']=='residual' and not right.any() else 1
                q['arg']=arg
                d=json.loads(raw)
                root=d['out']
                if t[0]==0: d['nodes'][root][arg]=1
                else:
                    binding=d['nodes'][root][1]
                    if arg==1:
                        affine=d['nodes'][binding][1]
                        d['nodes'][affine][1]=1
                    else:d['nodes'][binding][2]=1
                cut=json.dumps(d,sort_keys=True,separators=(',',':'))
                assert cut!=raw
                q['cut_sha']=sha(cut)
                assert sha(emit(t))==q['vm']
            else:cut=raw
            jobs['cut'+str(i)]=[seen,cut]
            jobs['restored'+str(i)]=[seen,emit(t)]
        ans=refit(jobs)
        for i,(r,q) in enumerate(zip(records,rows)):
            y=truth(r['seed'])[0][r['kind']]
            ask=split(r['seed'],r['start'])[2]
            a,z=ans[str(i)]
            assert ans[str(i)]==ans['restored'+str(i)]
            assert a==q[n]['head'] and q[n]['correct']==int((np.array(z)[ask]==y[ask]).sum())
            assert q[n]['all']==int((np.array(z)==y).sum())
            q[n]['cut']=int((np.array(ans['cut'+str(i)][1])[ask]==y[ask]).sum())
    for q in rows:print(json.dumps(q),flush=True)
if __name__=='__main__':main(sys.argv[1])
