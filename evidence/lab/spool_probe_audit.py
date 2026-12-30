"""Post-deployment support audit. No learning, ranking or choice inputs."""
import sys,json
from pathlib import Path
from collections import Counter,defaultdict
from .spool_verify import device,physical
from .spool_counter import different
from .context_report import read

def audit(root):
    out=defaultdict(lambda:defaultdict(Counter))
    for h in range(20,28):
        for r,z in zip(read(root/f'probe{h}.jsonl',21)[1:],read(root/f'grade{h}.jsonl',20),strict=True):
            assert (r['kind'],r['seed'])==(z['kind'],z['seed'])
            k=r['kind']
            if k not in ('short','long','splice'):continue
            _,t,_=device(r['seed'],k)
            truth=t['graph'],t['labels']
            labels=list(dict.fromkeys(v for w,y in r['arms']['target']['data'][:8] for v in y))
            cache={}
            def exact(m):
                key=tuple(map(tuple,m))
                if key not in cache:
                    g,s=physical(m)
                    cache[key]=different((g,[labels[q[0]] for q in s]),truth) is None
                return cache[key]
            for a,q in r['arms'].items():
                c=out[k][a]
                c['episodes']+=1
                earliest=0
                for j,e in enumerate(q['events'],8):
                    before=e['before']
                    cand=before['candidates']
                    c['steps']+=1
                    if not cand:c['no_candidate']+=1
                    elif not e['survivors']:c['all_missed']+=1
                    if any(exact(m) for m in cand):
                        c['truth_in_forecasts']+=1
                        if not earliest:earliest=j
                        assert any(exact(m) for m in e['survivors'])
                    if len(set(map(tuple,before['predictions'])))>1:c['dissent']+=1
                if earliest:c['ever_exact']+=1
                correct=bool(z['scores'][a]['16']['shared'][1])
                assert correct==exact(q['winner'])
                if correct:c['solved']+=1
                elif any(exact(m) for m in q['finalists']):c['rank_loss']+=1
                else:c['absent']+=1
                if earliest and not correct:c['seen_but_failed']+=1
                if not earliest and not correct:c['never_and_failed']+=1
    return out
if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1])),indent=1))
