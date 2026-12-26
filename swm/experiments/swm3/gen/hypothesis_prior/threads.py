"""Conversation threads of every logged call (the calltable's `conv` is the FIRST-MESSAGE identity, which collapses
slots: with 2 examples all 5 slots receive the identical first message). A call's parent is the call whose messages
plus reply are its own messages minus the last user note (forced continuations: minus the cut tail and FORCE).
Writes $CARC_WORK/analysis/hp_threads.json {run|step|order: thread id}."""
import json, hashlib, os, re, sys
from pathlib import Path
W = Path('/home/user/carc/runs')


def h(x):
    return hashlib.sha1(json.dumps(x, sort_keys=True).encode()).hexdigest()


def main():
    rows = [json.loads(x) for x in (W / 'analysis' / 'calltable.jsonl').read_text().splitlines()]
    runs = sorted({r['run'] for r in rows})
    out = {}
    stats = [0, 0]
    for run in runs:
        d = W / run
        recs = {json.loads(x)['step']: json.loads(x) for x in (d / 'records.jsonl').read_text().splitlines() if x.strip()}
        calls = [json.loads(x) for x in (d / 'calls.jsonl').read_text().splitlines() if x.strip()]
        tagged = all('step' in (c.get('ctx') or {}) for c in calls)
        blocks = {}
        if tagged:
            for c in calls:
                blocks.setdefault(c['ctx']['step'], []).append(c)
        else:
            i = 0
            for st in sorted(recs):
                r = recs[st]['resources']
                n = int(r.get('llm_calls', 0) + r.get('strong_calls', 0))
                blocks[st], i = calls[i:i + n], i + n
        for st, blk in blocks.items():
            index = {}
            tid = {}
            nthreads = 0
            for k, c in enumerate(blk):
                msgs = c['messages']
                forced = (c.get('purpose') or '').endswith('_forced')
                orig = msgs[:-2] if forced else msgs
                reply = (c.get('reply') or '').strip() or '(no reply)'
                parent = None
                if forced:
                    parent = index.get(('cut', h(orig)))
                elif len([m for m in msgs if m['role'] == 'user']) > 1:
                    parent = index.get(('done', h(msgs[:-1])))
                if parent is None:
                    tid[k] = nthreads
                    nthreads += 1
                    stats[0] += 1
                else:
                    tid[k] = tid[parent]
                    stats[1] += 1
                index[('done', h(orig + [{'role': 'assistant', 'content': reply}]))] = k
                index[('cut', h(msgs))] = k
                out[f'{run}|{st}|{k}'] = tid[k]
    (W / 'analysis' / 'hp_threads.json').write_text(json.dumps(out))
    print('calls', len(out), 'new threads', stats[0], 'continuations', stats[1])


if __name__ == '__main__':
    main()
