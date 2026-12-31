"""Read pair_bound.cpp output from stdin. No unknown labels enter a fit."""
import json
import math
import sys


def aggregate(lines):
    measures = ['separate', 'shared', 'cold', 'cold_minus_separate', 'cold_minus_shared']
    groups = {}
    for line in lines:
        i, n, wrong, active, *z = line.split()
        i, n = int(i), int(n)
        assert i in (0, 1) and n >= 2 and len(z) == 10
        group = 'Undo' if i else 'Hold'
        assert group not in groups
        values = {}
        for j, key in enumerate(measures):
            total, squares = map(float, z[2*j:2*j+2])
            mean = total/n
            variance = max(0., (squares-n*mean*mean)/(n-1))
            length = (.5, .5, 1., 1.5, 1.5)[j]
            log = math.log(4*10/.05)
            width = math.sqrt(2*variance*log/n) + 7*length*log/(3*(n-1))
            values[key] = dict(mean=mean, variance=variance,
                               simultaneous95=[mean-width, mean+width])
        for label in ('separate', 'shared'):
            assert abs(values['cold_minus_'+label]['mean']
                       + values[label]['mean'] - values['cold']['mean']) < 1.e-9
        groups[group] = dict(seed=769553072+i, installations=n,
                             modeled_candidates=int(active), cold_mode_mismatch=int(wrong),
                             means=values)
    assert len(groups) == 2
    mixed = {}
    for key in measures:
        scores = [v['means'][key] for v in groups.values()]
        mixed[key] = dict(mean=sum(v['mean'] for v in scores)/2,
                          simultaneous95=[sum(v['simultaneous95'][j] for v in scores)/2
                                          for j in (0, 1)])
    groups['balanced'] = mixed
    return groups


if __name__ == '__main__':
    print(json.dumps(aggregate(sys.stdin), sort_keys=True, separators=(',', ':')))
