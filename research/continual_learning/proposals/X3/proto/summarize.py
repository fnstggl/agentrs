"""Aggregate ARCH-X3 results (main E1/E2 + stress) into markdown tables and one figure.
Usage: python summarize.py results/main_s0.json results/main_s1.json results/main_s2.json
"""
import json
import sys

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

FQI = 'FQI-per-task(3000 labelled)'


def ms(x, f='{:.3f}'):
    x = np.asarray(x, float)
    if len(x) == 0:
        return 'n/a'
    return (f + ' ± ' + f).format(np.mean(x), np.std(x))


def main(paths):
    R = [json.load(open(p)) for p in paths]
    methods = list(R[0]['per_seg'].keys())
    last = max(int(k) for k in R[0]['ckpt'])
    ck_keys = sorted(int(k) for k in R[0]['ckpt'])
    out = []
    out.append(f'Seeds: {[r["seed"] for r in R]}; segments: {len(R[0]["stream"])}; '
               f'seglen: {R[0]["args"]["seglen"]}; final checkpoint: {last}\n')
    # true counts
    tv, dc = [], []
    for r in R:
        st = [tuple(c) for c in r['stream']]
        tv.append(sum(len(set(c[j] for c in st)) for j in range(6)))
        dc.append(len(set(st)))
    out.append(f'True mechanism versions visited (sum_j M_j): {tv}; distinct joint contexts visited: {dc}\n')
    out.append('| method | modules | stored floats (M) | current-ctx NMSE (last 10 seg) | past-ctx NMSE median | '
               'past mean | past worst | unseen-combo NMSE median | unseen mean | id-acc past | id-acc unseen | '
               'purity | learn wall-clock s |')
    out.append('|' + '---|' * 13)
    for n in methods:
        mod = [r['per_seg'][n]['modules'][-1] for r in R]
        sto = [r['per_seg'][n]['storage'][-1] / 1e6 for r in R]
        cur = [np.mean(r['per_seg'][n]['cur_nmse'][-10:]) for r in R]
        c = [r['ckpt'][str(last)]['m'][n] for r in R]
        pm = [np.median(x['past']) for x in c]; pmean = [np.mean(x['past']) for x in c]
        pw = [np.max(x['past']) for x in c]
        um = [np.median(x['unseen']) for x in c]; umean = [np.mean(x['unseen']) for x in c]
        ia = [np.mean(x['past_idacc']) for x in c if x['past_idacc']]
        iu = [np.mean(x['unseen_idacc']) for x in c if x['unseen_idacc']]
        pu = [x['purity'] for x in c if 'purity' in x]
        wt = [r['time'][n] for r in R]
        out.append(f'| {n} | {ms(mod, "{:.1f}")} | {ms(sto, "{:.2f}")} | {ms(cur)} | {ms(pm)} | {ms(pmean)} | '
                   f'{ms(pw)} | {ms(um)} | {ms(umean)} | {ms(ia, "{:.2f}")} | {ms(iu, "{:.2f}")} | '
                   f'{ms(pu, "{:.3f}")} | {ms(wt, "{:.0f}")} |')
    # retention over time for the earliest contexts + worst degradation
    out.append('\nRetention of contexts first visited in segments 1-10 (mean NMSE over those contexts, mean over seeds):\n')
    out.append('| method | ' + ' | '.join(f'ckpt {k}' for k in ck_keys) + ' | max per-context degradation (NMSE at final '
               '- best earlier) | median per-context degradation |')
    out.append('|' + '---|' * (len(ck_keys) + 3))
    for n in methods:
        row = []
        for k in ck_keys:
            vals = []
            for r in R:
                ck = r['ckpt'][str(k)]
                vals.append(np.mean([v for v, s in zip(ck['m'][n]['past'], ck['past']) if s < 10]))
            row.append(f'{np.mean(vals):.3f}')
        degr_max, degr_med = [], []
        for r in R:
            hist = {}
            for k in ck_keys:
                ck = r['ckpt'][str(k)]
                for v, s in zip(ck['m'][n]['past'], ck['past']):
                    hist.setdefault(s, []).append(v)
            d = [h[-1] - min(h[:-1]) for h in hist.values() if len(h) > 1]
            degr_max.append(max(d)); degr_med.append(np.median(d))
        out.append(f'| {n} | ' + ' | '.join(row) + f' | {ms(degr_max)} | {ms(degr_med)} |')
    # planning
    out.append('\nPlanning on unseen (mechanism combination, objective) pairs. Score A = ratio of sums per seed, '
               'sum(R-R_random)/sum(R_oracle-R_random) over that seed\'s tasks (mean ± std over seeds); score B = median '
               'over all pooled tasks of the per-task normalised score (robust to tasks where oracle ~ random):\n')
    pk = sorted({int(k) for r in R for k in r['plan']})
    keys = methods + [FQI]
    out.append('| checkpoint | n tasks | ' + ' | '.join(f'{k} A / B' for k in keys) + ' |')
    out.append('|' + '---|' * (len(keys) + 2))
    for k in pk:
        rows = [row for r in R for row in r['plan'].get(str(k), [])]
        cells = []
        for m in keys:
            A = []
            for r in R:
                rr = r['plan'].get(str(k), [])
                if rr:
                    A.append(sum(x[m] - x['random'] for x in rr) / sum(x['oracle'] - x['random'] for x in rr))
            B = np.median([(x[m] - x['random']) / (x['oracle'] - x['random']) for x in rows])
            cells.append(f'{ms(A, "{:.2f}")} / {B:.2f}')
        out.append(f'| {k} | {len(rows)} | ' + ' | '.join(cells) + ' |')
    raw_or = [row['oracle'] for r in R for k in r['plan'] for row in r['plan'][k]]
    raw_rd = [row['random'] for r in R for k in r['plan'] for row in r['plan'][k]]
    out.append(f'\n(raw mean returns over all tasks: oracle {np.mean(raw_or):.2f}, random {np.mean(raw_rd):.2f}; '
               + ', '.join(f"{m} {np.mean([row[m] for r in R for k in r['plan'] for row in r['plan'][k]]):.2f}"
                           for m in keys) + ')\n')
    txt = '\n'.join(out)
    print(txt)
    # figure: modules vs segments
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for n, col in zip(methods, ['C0', 'C1', 'C2', 'C3', 'C4', 'C5']):
        if n in ('JointRidge', 'ForgetRidge', 'MLP+replay'):
            continue
        for i, r in enumerate(R):
            ax[0].plot(np.arange(1, len(r['per_seg'][n]['modules']) + 1), r['per_seg'][n]['modules'], col,
                       alpha=0.7, label=n if i == 0 else None)
    for i, r in enumerate(R):
        st = [tuple(c) for c in r['stream']]
        tvc = [sum(len(set(c[j] for c in st[:t + 1])) for j in range(6)) for t in range(len(st))]
        dcc = [len(set(st[:t + 1])) for t in range(len(st))]
        ax[0].plot(np.arange(1, len(st) + 1), tvc, 'k--', alpha=0.6, label='true mechanisms visited' if i == 0 else None)
        ax[0].plot(np.arange(1, len(st) + 1), dcc, 'k:', alpha=0.6, label='distinct contexts visited' if i == 0 else None)
    ax[0].set_xlabel('segment (task shift)'); ax[0].set_ylabel('modules'); ax[0].legend(fontsize=7)
    for n, col in zip(methods, ['C0', 'C1', 'C2', 'C3', 'C4', 'C5']):
        y = np.mean([r['per_seg'][n]['cur_nmse'] for r in R], 0)
        ax[1].plot(np.arange(1, len(y) + 1), y, col, label=n)
    ax[1].set_yscale('log'); ax[1].set_xlabel('segment'); ax[1].set_ylabel('current-context NMSE (mean of seeds)')
    ax[1].legend(fontsize=7)
    tag = 'v1' if '_v1' in paths[0] else 'v2'
    fig.tight_layout(); fig.savefig(f'results/main_curves_{tag}.png', dpi=110)
    return txt, tag


if __name__ == '__main__':
    txt, tag = main(sys.argv[1:])
    with open(f'results/main_tables_{tag}.md', 'w') as fh:
        fh.write(txt + '\n')
