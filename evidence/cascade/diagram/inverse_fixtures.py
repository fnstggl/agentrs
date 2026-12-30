"""Deterministic component checks on locally generated examples."""
import json
from random import Random
from collections import Counter

if __package__:
    from . import invert
else:
    import invert


def plant(program,tape):
    answer = []
    history = [0]*5
    for i,row in enumerate(tape):
        v = 4*row[0]
        for channel,mode,op in program:
            z = 2*row[channel]
            r = 2*tape[i-1][channel] if i else 0
            u = (z,z-r,r,history[channel])[mode]
            v = (v+u,v-u,round(v*(8+u)/8),round(v*(8-u)/8))[op]
            v = max(-12,min(v,12))
        answer.append(v)
        history = [round(s/2+x) for s,x in zip(history,row)]
    return answer


def sample(k,n=16):
    rng = Random('sensor-candidate-selftests/'+str(k))
    modes = [0]*3+[1]*2+[2+k%2]*3
    rng.shuffle(modes)
    ops = [0]*4+[2]*4
    rng.shuffle(ops)
    program = [[rng.randint(1,4),modes[i],ops[i]+rng.randrange(2)] for i in range(8)]
    b = rng.randint(-8,8)
    data = []
    for i in range(n):
        tape = [[rng.randint(-2,2) for _ in range(5)] for _ in range(6)]
        if i==0:
            for row in tape[:-1]:
                row[1:] = [0]*4
        data.append([tape,[b]+[b+q for q in plant(program,tape)]])
    return program,data


def fixtures(n):
    totals,peaks = Counter(),Counter()
    for k in range(200):
        truth,rows = sample(k,n)
        programs,s = invert.enumerate_programs(rows)
        assert truth in programs
        for p in programs:
            for tape,raw in rows:
                assert plant(p,tape)==[v-raw[0] for v in raw[1:]]
        tests,a = invert.separators(programs)
        selected = programs[a['selection']]
        if not a['diagram_capped']:
            signatures = [tuple(plant(p,t)[-1] for t in tests) for p in programs]
            assert len(set(signatures))==a['classes']
            assert all(len(set(column))>1 for column in zip(*signatures))
        totals.update(cases=1,singleton=int(len(programs)==1),one_class=int(a.get('classes')==1),
                      truth_in_support=int(truth in programs),control=s['control'],capped=s['capped'],
                      diagram_capped=a['diagram_capped'],witnesses=len(tests))
        for name in ('transition_images','reach_images','extensions','interval_checks','survivors',
                     'work','diagram_work','diagram_nodes','diagram_pairs','diagram_attempts'):
            value = (s if name in s else a)[name]
            totals[name] += value
            peaks[name] = max(peaks[name],value)
        if tests:
            i,stats = invert.acquire(programs,tests)
            assert stats['scores'][i]>0
            wanted = plant(truth,tests[i])
            size = sum(plant(p,tests[i])==wanted for p in programs)
            assert 1<=size<len(programs)
            totals.update(split_cases=1,split_unique=int(size==1),split_eliminated=len(programs)-size)
        rng = Random('sensor-hold-selftests/'+str(k))
        for _ in range(16):
            tape = [[rng.randint(-2,2) for _ in range(5)] for _ in range(12)]
            wanted = plant(truth,tape)
            prediction = plant(selected,tape)
            assert wanted==prediction or a.get('classes')!=1
            totals.update(held=1,first=int(plant(programs[0],tape)[-1]==wanted[-1]),
                          medoid=int(prediction[-1]==wanted[-1]))
    return dict(totals=dict(totals),peaks=dict(peaks))


if __name__=='__main__':
    print(json.dumps({n:fixtures(n) for n in (8,16,32)},sort_keys=True,indent=2))
