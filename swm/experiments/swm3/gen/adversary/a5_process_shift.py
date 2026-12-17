"""A5: are PROCESS statistics shared between the stream's first encounters (T_train) and the held-out families
(T_test)? Same code, same models (escalation config = A_esc). If the process is 'the same on every family' then its
statistics should match; if they differ by large factors, process-level knowledge is a statistic of
(process x task distribution) and its transfer needs distributional overlap too."""
import sys; sys.path.insert(0, '.')
from common_adv import *
from collections import Counter
def stats(T):
    n = len(T)
    first = [t['submits'][0] for t in T if t['submits']]
    kinds = Counter((s['kind'], s['correct']) for t in T for s in t['submits'] if s['kind'] != 'fallback')
    def rate(kind):
        a = kinds.get((kind, True), 0); b = kinds.get((kind, False), 0)
        return (a, a + b)
    w1 = sum(1 for t in T if t['submits'] and t['submits'][0]['calls'] <= 5 and t['submits'][0]['kind'] == 'unanimous')
    # consistent-member P(correct) proxy: share of non-fallback submissions that are correct
    nf = [s for t in T for s in t['submits'] if s['kind'] != 'fallback']
    calls_to_first = [t['submits'][0]['calls'] for t in T if t['submits'] and t['submits'][0]['kind'] != 'fallback']
    return {'n': n, 'solved': sum(t['solved'] for t in T) / n,
            'first_submit_correct': sum(1 for s in first if s['correct']) / n,
            'solved_wave1_unanimous': w1 / n,
            'unanimous_correct': rate('unanimous'), 'single_correct': rate('single'), 'plurality_correct': rate('plurality'),
            'escalated_correct': rate('escalated'),
            'P(correct | non-fallback submit)': (sum(s['correct'] for s in nf), len(nf)),
            'mean calls before first consistent submit': sum(calls_to_first) / max(1, len(calls_to_first)),
            'mean bought': sum(t['bought'] for t in T) / n}
S = [json.loads(x) for x in open('/home/user/carc/runs/f200r_ours/trace.jsonl') if x.strip()]
first_enc = [t for t in S if 'new' in t['path']]
out = {'stream_first_encounters': stats(first_enc)}
for pre, name in [('tAx', 'A_esc'), ('tA', 'A')]:
    out[name] = stats([t for _, _, t in traces(pre)])
for k, v in out.items():
    print(k); [print('   ', a, b) for a, b in v.items()]
json.dump(out, open(OUT / 'a5_process_shift.json', 'w'), indent=1)
