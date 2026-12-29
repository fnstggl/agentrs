"""Unique recorded process-time lower bound. See README for exclusions."""
from pathlib import Path
import json


def get(name):
    return json.loads(Path(__file__).with_name(name+'.json').read_text())


def account():
    p=get('panels')
    b=get('live_familiar')
    a=get('live_novel')
    h=get('horizons')
    r=get('routes')
    l=get('lineage')
    m=get('integration')
    c=get('confirm')
    f=get('fixed_start')
    assert a['practice_cpu_s']==b['practice_cpu_s']==h['action_practice_s']
    assert h['graph_practice_s']==r['practice_cpu_s']==l['shared_collection_s'][0]
    assert m['practice_cpu_s']==c['practice_cache_s']==f['cache_s'][0]
    entries={
        'recovery':get('recovery')['cpu_seconds'],
        'panels':p['practice_s']+p['training_s']+p['familiar']['cpu_s']+p['novel']['cpu_s'],
        'purchases':a['practice_cpu_s']+a['study_cpu_s']+b['study_cpu_s'],
        'routing':r['training_cpu_s']+r['practice_cpu_s']+r['evaluation_cpu_s'],
        'allocation':h['total_s'],
        'lineage':sum(l['shared_collection_s'][1:])+sum(t['cpu_s'] for t in l['runs']),
        'mixture':m['training_cpu_s']+m['practice_cpu_s']+sum(m[k]['collection_cpu_s'] for k in ('mix_full.npz','mix_probe.npz')),
        'third':c['test_cache_s']+c['training_evaluation_cpu_s'],
        'caller':get('caller')['total_cpu_s'],
        'attribution':get('attribution')['cpu_s']+get('balanced')['cpu_s'],
        'fixed_start':f['cpu_s']+sum(f['cache_s'][1:]),
        'switches':get('switchboard')['total_cpu_s']+get('capacity')['cpu_s']}
    return dict(unit='process CPU seconds',phases=entries,lower_bound=sum(entries.values()),
                missing=['initial tw0 replay','exploratory and failed runs','tests and imports',
                         'unmeasured summary work','upstream development and original research'])
    

if __name__=='__main__':
    print(json.dumps(account(),indent=2))
