"""Summarize public development panels. No learner, simulator or worker imports."""
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys

RUNS = {'study': (7220, 64), 'adaptive': (8210, 48), 'compose': (9130, 48)}
OUT = Path('panels.tsv')
REPORT = Path('PANELS.md')
DOM = dict(p='practice', a='absent', s='sqlite', r='relay', x='parity', n='noise',
           c='cross', h='partial', f='fresh')
SHORT = {v:k for k,v in DOM.items()}
T7 = 2.364624251
# Five decimal places in natural log units. All starting losses are ln(4).
def pack(x):
    return str(round(x * 100000))

def compress():
    rows = [['seed','set','arm','cpu_ms',*[f'L{i}_1e5' for i in range(1,9)]]]
    for panel,(base,count) in RUNS.items():
        for seed in range(base,base+8):
            r=json.loads(Path(f'results/{panel}_{seed}.json').read_text())
            assert (seed,count)==(r['seed'],r['n'])
            def put(d,a,seconds,scores=()):
                rows.append([seed,d,a,round(1000*seconds),*(['']*(8-len(scores))),*map(pack,scores)])
            put('-', 'fit', r['cpu_fit'])
            put('-', 'total', r['cpu'])
            for a,v in r.get('training',{}).items():
                put('-',a,v['cpu'])
            for name in DOM.values():
                for a,v in r['sets'].get(name,{}).items():
                    q=v['nll']
                    assert len(q)==9 and abs(q[0]-math.log(4))<1e-5
                    assert len(v['last'])==count and abs(mean(v['last'])-q[8])<1e-6
                    put(SHORT[name],a,v['cpu'],q[1:])
                    if 'erase_nll' in v:
                        put(SHORT[name],'erase',v['check_cpu'],[v['erase_nll']])
    with OUT.open('w') as f:
        csv.writer(f,delimiter='\t',lineterminator='\n').writerows(rows)

def report():
    data={}
    with OUT.open() as f:
        tab=csv.reader(f,delimiter='\t')
        next(tab)
        for seed,d,a,ms,*values in tab:
            key=(int(seed),DOM.get(d,d),a)
            assert key not in data and len(values)==8
            data[key]=(int(ms)/1000,[math.log(4)]+[int(v)/1e5 if v else None for v in values])
    assert len(data)==8*(45+54+36+3+6+5)
    lines=[]
    add=lines.append
    add('''# Acquisition panels

Natural log loss on twelve unseen actions, lower is better. At zero probes all arms predict uniformly with loss 1.38629. Each policy can buy eight probes. Random schedules share observations. Active policies can choose different probes. Each row averages eight streams equally. Each stream has 64 tasks per source for study, 48 for adaptive and 48 per condition for compose.

Paired gains are control minus candidate loss after eight probes. Intervals are descriptive 95% t intervals on eight paired stream differences with seven degrees of freedom. One stream counts once because its recipients share training or memory. No adjustment for multiple comparisons. A star requires a positive lower bound and a reduction of at least 10% relative to the named control. Check the absolute losses too. Beating a weak control can still leave the learner below uniform prediction.

CPU seconds include all arms in each panel, including failed scientific comparisons, from each run's internal timer. Fit is a subset of total. It covers all fitted alternatives together, including generating training tasks for study and adaptive. In compose it covers building banks after task generation. Arm clocks include forecasting, probe selection and scoring. The erase timer includes the rebuild check. Estimates omit development runs, imports, reduction, experiment design and external work. They do not establish all-in efficiency.
''')
    for panel,(base,count) in RUNS.items():
        seeds=range(base,base+8)
        def clock(d,a):
            return sum(data[i,d,a][0] for i in seeds)
        def series(d,a,t=8):
            return [data[i,d,a][1][t] for i in seeds]
        add(f"## {panel} · {base} to {base+7}\n")
        add(f"Recorded {clock('-','total'):.2f} CPU seconds including {clock('-','fit'):.2f} for preparation and fit.\n")
        add({
            'study': 'The learner is supplied a low-arity binary program catalogue. The synthetic prior uses 256 practice tasks. The database arm uses prior SQLite tasks. A SQLite task predicts query-plan flags on synthetic data. Absent and parity are unseen in practice but exist within the hypothesis class. Compare kernel to random schedules to avoid attributing a probe-selection advantage to representation.',
            'adaptive': 'One learned update per practice stream with 300 optimizer steps and 16 responses per practice task. Experience counts are 4, 32 and 256. Practice, relay and SQLite are represented in training. The no_relay control also halves the number of distinct training tasks. Policy applies a one-step information heuristic to the learned predictions. Mix combines neural, structural and uniform predictors. Stream carries expert trust across batches. The stream policies can buy different evidence and update their own trust.',
            'compose': 'Cross recombines two known response tables never paired before. Partial replaces one table and fresh replaces both. The 132-task archive costs 2,640 observed responses per stream. The learner knows the two-bit observation model and receives stable command identities. It never has to infer the underlying relay or database implementation. Oracle contains old components only. Crossed applies a common command permutation to the archive. Robust and active both reserve .16 probability for an unknown component, compared with .002 for 132. Erase removes the first four observed likelihood factors with no rereading. Reconstructing from exactly the same observations must match carry by assertion. This measures the value of prefix information under the supplied prior. It does not establish that carrying state beats rereading.'
        }[panel]+'\n')
        domains=[d for d in DOM.values() if any(k[0]==base and k[1]==d for k in data)]
        arms=list(dict.fromkeys(a for i,d,a in data if i==base and d!='-'))
        add('| Arm | '+' | '.join(domains)+' | CPU s across sources |')
        add('|---|'+'---:|'*(len(domains)+1))
        for a in arms:
            eligible=[d for d in domains if (base,d,a) in data]
            vals=[f'{mean(series(d,a)):.4f}' if d in eligible else '·' for d in domains]
            add(f"| {a} | "+' | '.join(vals)+f" | {sum(clock(d,a) for d in eligible):.2f} |")
        add('\n| Test | Candidate | Control | Gain | 95% interval |')
        add('|---|---|---|---:|---:|')
        pairs={
            'study':'synthetic/cold syn_random/cold_random synthetic/syn_random database/cold database/db_random synthetic/p32 database/p32 database/p4 database/shuffled',
            'adaptive':'256/32 256/shuffled policy/256 stream/mix stream/stream_random',
            'compose':'132/64 132/whole 132/unmerged 132/crossed robust/132 active/robust robust/erase'
        }[panel]
        for d in domains:
            for pair in pairs.split():
                a,b=pair.split('/')
                if (base,d,a) not in data or (base,d,b) not in data: continue
                if d=='sqlite' and pair=='synthetic/p32': continue
                y=series(d,b)
                delta=[v-u for u,v in zip(series(d,a),y)]
                mu=mean(delta)
                hw=T7*stdev(delta)/math.sqrt(len(delta))
                flag=' ★' if mu>hw and mu>=.10*mean(y) else ''
                add(f'| {d} | {a} | {b} | {mu:+.4f}{flag} | [{mu-hw:+.4f}, {mu+hw:+.4f}] |')
        add('\nFirst probe count reaching the same random-order model’s eight-probe mean. This compares group means. When the target is worse than uniform, crossing is uninformative. A dash means no crossing by eight.\n')
        checks={'study':['synthetic/syn_random','database/db_random'], 'adaptive':['policy/256','stream/stream_random'], 'compose':['active/robust']}[panel]
        for pair in checks:
            a,b=pair.split('/')
            words=[]
            for d in domains:
                if (base,d,b) not in data: continue
                target=mean(series(d,b))
                steps=next((i for i in range(9) if mean(series(d,a,i))<=target),'–')
                words.append(d+' '+(str(steps) if target<math.log(4) else 'uninformative'))
            add(f"- {a} vs {b} · "+', '.join(words))
        add('')
    add('''## Reproduce

Run `python reduce.py` with all 24 JSON results in `results/`. Run `python reduce.py --verify` to reconstruct these tables from the checked-in TSV alone. The TSV gives mean losses for each stream in units of 0.00001 nats at 1 through 8 observations. Zero is implicit. The erase check has only a terminal loss. Times are rounded to milliseconds. The rows marked `-` record panel clocks and individual training costs when available.

Set keys are p practice, a absent, s SQLite, r relay, x parity, n noise, c cross, h partial and f fresh. Panel membership follows the seed ranges above. The published stream summaries allow arithmetic checks. Reproducing the interventions requires the generators and learners.''')
    return '\n'.join(lines)+'\n'

if __name__=='__main__':
    if sys.argv[1:]==['--verify']:
        if REPORT.read_text()!=report(): raise ValueError('report differs')
        print('Panel arithmetic verified.')
    elif len(sys.argv)==1:
        compress()
        REPORT.write_text(report())
    else: raise SystemExit('python reduce.py [--verify]')
