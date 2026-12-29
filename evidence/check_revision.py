"""Independent archive checks. No simulator or investigator import."""
import json
import sys
import numpy as np

def read(paths):
    return [json.loads(l) for p in paths for l in open(p)]

def contrast(x):
    x=np.array(x)
    return dict(mean=x.mean().item(),positive=int((x>0).sum()),
                without_best=((x.sum()-x.max())/(len(x)-1)).item(),
                without_worst=((x.sum()-x.min())/(len(x)-1)).item())

def check_py(data):
    assert len(data)==12
    rows=[]
    for i,b in enumerate(data):
        assert b['idx']==i and b['seed']==1690000+i*2000 and len(b['rows'])==8
        for j,q in enumerate(b['rows']):
            assert q['pair']==j//2 and q['side']==j%2
            assert q['initial']==b['rows'][j//2*2]['initial']
            assert q['ids'][0]==b['rows'][j//2*2]['ids'][0]
            m=q['live']
            assert len(q['trace'])==m and [s[0] for s in q['trace']]==q['ids'][:m]
            assert len(set(q['ids']))==len(q['ids'])==8
            assert q['choices'][m]==q['restart']
            assert q['choices'][0]==q['design'][0]==q['passive'][0]==q['cross'][0]
            if not any(q['informative'][:m]):
                assert q['cross'][m]==q['restart'] and q['cross_tree']==q['final']
            rows.append(q)
    live=np.array([q['restart'][0] for q in rows])
    cost=np.array([q['live'] for q in rows])
    alt={'initial':[q['choices'][0][0] for q in rows],
         'held':[q['held'][0] for q in rows],
         'cross':[q['cross'][q['live']][0] for q in rows],
         'design2-active2':[q['design'][2][0]-q['choices'][2][0]+u for q,u in zip(rows,live)]}
    out=dict(errors={k:contrast((np.array(z)-live).reshape(12,8).mean(1)) for k,z in alt.items()},
             mse=live.mean().item(),restart_equal=len(rows),bought=int(sum(cost)),live_fits=int(sum(cost+1))*8800,
             other_fits=len(rows)*8800*(1+5*9),above_point_one=int(sum(live>.1)))
    for key in ('nonlinear','variance','two'):
        j=np.array([q[key] if key!='two' else 2 for q in rows])
        z=np.array([q['choices'][m][0] for q,m in zip(rows,j)])
        out[key]=contrast((z-live+.003*(j-cost)).reshape(12,8).mean(1))
    return out

def check_node(data):
    assert len(data)==24
    for i,b in enumerate(data):
        assert b['i']==100+i and len(b['rows'])==12
        for j,q in enumerate(b['rows']):
            assert (q['i'],q['j'],q['k'])==(100+i,j//6,j%2)
            assert q['caseName']==['same','translated','rotated'][j//2%3]
            assert q['seed']==8498003+773*(100+i)+31*(j//6)
            assert len({s['q'] for s in q['steps']})==len(q['steps'])==8
            assert q['steps'][0]['q']==b['rows'][j//2*2]['steps'][0]['q']
            assert q['scores']['live']==q['scores']['erased']==q['curve'][-1]
            assert q['scores']['fixedActive']==q['control'][-1]
            assert q['liveFits']==9*2200*b['versions']
            assert q['fits']==2200*((4*9+1)*b['versions']+4*9)
            if q['version']==0:
                assert q['scores']['undo']==q['scores']['live']
    out={}
    for name in ('same','translated','rotated'):
        block=[[q for q in b['rows'] if q['caseName']==name] for b in data]
        rows=[q for b in block for q in b]
        out[name]=dict(mse=np.mean([q['scores']['live'] for q in rows]).item(),
            deltas={key:contrast([np.mean([q['scores'][key]-q['scores']['live'] for q in b]) for b in block])
                    for key in rows[0]['scores']},
            restart_equal=len(rows),above_point_one=sum(q['scores']['live']>.1 for q in rows))
    return out

if __name__=='__main__':
    print(json.dumps((check_py if sys.argv[1]=='py' else check_node)(read(sys.argv[2:])),indent=2))
