"""Recompute the pilot and the additional conditional-purchase diagnostics."""
from pathlib import Path
import json
import numpy as np
from .schema import require


def read(directory,name):
    return [json.loads(l) for l in (directory/name).read_text().splitlines()]


def summary(data,checks,cross,probes):
    seeds=list(range(101,109))
    for rows in (data,checks):
        require([(r['seed'],r['shuffled']) for r in rows]==[(k,b) for k in seeds for b in (False,True)])
    require([r['seed'] for r in cross]==seeds)
    for i,r in enumerate(data):
        require([s['k'] for s in r['snapshots']]==[0,100,1000,10000])
        require(r['snapshots'][0]==data[i^1]['snapshots'][0] and r['random']==data[i^1]['random'])
        require(r['snapshots'][-1]['quality']==checks[i]['live'])
        require(r['train']['fits']==10000 and 10000<=r['train']['steps']<=20000 and
                0<=r['train']['steps']-r['train']['readings']-r['presses']-r['train']['resets']<=10000)
        require(r['train']['fees']==r['train']['readings']*30+r['presses']*5+r['train']['resets']*20)
        for s in r['snapshots']+[r['random']]:
            require(len(bytes.fromhex(s['solved']))*8==r['size'])
            require(int(s['solved'],16).bit_count()/r['size']==s['quality'])
            require(abs(s['quality']-s['price']/1000-s['net'])<1e-10)
    idx=np.random.default_rng(202681).integers(8,size=(50000,8))
    def measure(x):
        x=np.array(x,float)
        require(x.shape==(8,))
        return [round(float(v),7) for v in (x.mean(),*np.quantile(x[idx].mean(1),[.025,.975]))]
    def compare(x,y):
        return measure(np.array(x)-np.array(y))
    results={}
    success=True
    for key in ('quality','net'):
        curve=np.array([[s[key] for s in r['snapshots']] for r in data])
        ours=curve[::2,-1]
        controls={'uniform':[s['random'][key] for s in data[::2]],
                  'shuffled':curve[1::2,-1],'start':curve[::2,0],
                  'press_read':[r['random_press_sample']-(.035 if key=='net' else 0) for r in checks[::2]],
                  'correlation':[r['correlation']-(.035 if key=='net' else 0) for r in checks[::2]]}
        result=dict(real=[measure(x) for x in curve[::2].T],
                    permuted=[measure(x) for x in curve[1::2].T],
                    controls={k:measure(x) for k,x in controls.items()},
                    delta={k:compare(ours,x) for k,x in controls.items()})
        success &= all(result['delta'][k][1]>0 for k in ('uniform','shuffled','start'))
        results[key]=result
    results['mechanism']={k:measure([q[k] for q in checks[::2]]) for k in
            ('pressed','useful','both','last_sample','diagnostic_sample','no_reply','false_reply',
             'flip_goal_choice','flip_decoy_choice','useful_both_polarities')}
    results['conditional']={k:measure([r[k] for r in cross]) for k in
            ('original_press','read_if_useful','read_if_useless','stop_if_useless','changed')}
    results['counterfactual']={k:[measure([r['quality_net'][k][j] for r in cross]) for j in (0,1)]
                               for k in cross[0]['quality_net']}
    require([x['seed'] for x in probes]==seeds)
    results['readout']={k:[measure([r[k][j] for r in probes]) for j in (0,1)]
                        for k in ('direct','rotated','mean_log_odds')}
    results['readout']['policy']=measure([r['policy'] for r in probes])
    results['all_cpu_seconds']=sum(b['cpu_ns'] for b in
             [b for r in data for b in (r['train'],r['verification'])]+
             [r['work'] for r in checks]+[r['bill'] for r in cross+probes])/1e9
    results['met_80']=[r['seed'] for r in data[::2] if r['snapshots'][-1]['quality']>=.8]
    results['C05']=bool(success)
    return results


if __name__=='__main__':
    folder=Path(__file__).parent.parent
    print(json.dumps(summary(*(read(folder,name) for name in
          ('pilot.jsonl','pilot_check.jsonl','pilot_cross.jsonl','pilot_probe.jsonl'))),indent=1))
