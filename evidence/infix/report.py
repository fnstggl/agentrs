"""Recover early, frozen and reconstructed grades from the published locks."""
from collections import Counter,defaultdict
from pathlib import Path
import sys
from work.route import digest,canonical
from .screen import KINDS,code,load,check
from .condition import M


def report(root):
    cost = Counter()
    charges = defaultdict(Counter)
    scores = defaultdict(Counter)
    cases = defaultdict(list)
    coverage = Counter()
    controls = Counter()
    for phase in ('16','32','acquire'):
        check(load(root/phase/'key')==code())
    def read(phase,name):
        a,t = load(root/phase/name)
        cost[phase] += t['total'][0]
        cost['peak_kib'] = max(cost['peak_kib'],t['peak'])
        return a
    for k in KINDS:
        for g in range(16):
            fn = f'{g}-{k}.json'
            data = read('acquire',fn)
            h = digest(canonical(data))
            check(data['lock']==digest(canonical(data['early'])))
            for phase,key in [('early',data['early']),('fixed',data['fixed']['late']),('active',data['active']['late'])]:
                p = key['prior']
                q = key['native']
                reps = sum(r['count']//(M if m=='immediate' else 1) for m,r in p['strata'].items())
                if q['complete']:
                    check(q['canonical']==reps)
                cases[f'{phase}-{k}'].append(reps)
                coverage[phase+'-complete'] += int(q['complete'])
                coverage[phase+'-full'] += int(q['full_support'])
                coverage[phase+'-single'] += int(reps==1)
                coverage[phase+'-sample'] += p['size']
                coverage[phase+'-mock'] += p['profiles']
                coverage[phase+'-native_mock'] += q['mock_rollouts']
                coverage[phase+'-filter'] += sum(part['checks'] for part in p['strata'].values())
                if phase!='early':
                    tape = data[phase]['tape']
                    check(key['prefix']==digest(canonical([tape['x'],tape['y']])))
                    check(data['early']['prefix']==digest(canonical([tape['x'][:16],tape['y'][:16]])))
                    for name in ('resets','buttons','replies','tokens'):
                        charges[phase][name] += tape[name]
            f = read('16',fn)
            late = read('32',fn)
            check(h==late['commit']==f['commit'] and f['truth']==late['truth'])
            for n,r in (('16',f),('32',late)):
                for tag,s in r['scores'].items():
                    design,when,arm = tag.split('-')
                    model = data['early'] if when=='early' else data[design]['late']
                    check(s['sha']==model['graphs'][arm]['sha'] and len(s['answers'])==128)
                    label = f'{k}-{design}-{when}-{n}'
                    scores[label][arm] += s['hits']
                    scores[label][arm+'-error'] += s['mae_sum']
                    scores[label][arm+'-exact'] += int(s['hits']==128)
                    controls['deployments'] += 1
                    if when=='early' and n=='32':
                        prior = f['scores']['fixed-early-'+arm]
                        controls[f'{design}-{arm}-reverse'] += int(prior['reverse']!=s['reverse'])
                        check(prior['sha']==s['sha'])
    return dict(cost=cost,charges=charges,coverage=coverage,cases=cases,scores=scores,refit=controls)


if __name__=='__main__':
    print(canonical(report(Path(sys.argv[1]))).decode())
