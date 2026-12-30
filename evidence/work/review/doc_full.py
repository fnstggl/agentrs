"""Optional extra checks of local raw traces at 1,000 prior investigations."""
import json
import struct
from pathlib import Path

if __package__:
    from .doc_check import (check,sha,encode,library,commissioning,readback,word,rule,layout)
else:
    from doc_check import (check,sha,encode,library,commissioning,readback,word,rule,layout)


def verify(record,raw):
    check(sha(raw)==record['live_sha']==record['replay_sha'],'trace hash')
    report,log,tape,start = json.loads(raw)
    check(len(log)==len(tape)==24 and record['tape']==tape and start==record['prior'],'trace pairing')
    case = record['case']
    rows = commissioning(case)
    full = library(True)
    active = [i for i,h in enumerate(full) if all((h>>x&1)==(y^(case==1)) for x,y in rows)]
    reserve = []
    for n in range(8,33):
        if str(n) in report['snapshots']:
            snap = report['snapshots'][str(n)]
            check(snap['history']==rows and snap['reserve']==reserve,'prefix')
            check(sha(struct.pack('<'+'i'*len(active),*active))==snap['active'],'support hash')
            slots = snap['slots']
            tree = snap['tree']
            check(tree==record['snapshots'][str(n)] and sha(encode(layout(tree,'live')))==snap['sha'],
                  'snapshot')
            check(full[slots[0]]==readback(tree) and set(slots)<=set(active),'snapshot slots')
            if n==16:
                check(report['freeze']==tree==record['freeze'],'frozen artifact')
                check(record['slots16']==slots,'shortlist')
        if n==32:
            break
        event = log[n-8]
        x,y=tape[n-8]
        check(y==rule(case)>>x&1,'trace reply')
        check(event['n']==n and event['classes']==len(active),'trace class')
        logits=event['logits']
        check(len(logits)==64 and event['x']==x==max(range(64),key=logits.__getitem__),'action choice')
        check(all(logits[j]==-1000. for j,_ in rows),'used mask')
        slots=event['slots']
        check(set(slots)<=set(active) and len(slots)==len(set(slots))<=8,'proposal slots')
        check(event['voices']==[((full[j]>>x)&1)^(case==1) for j in slots],'candidate votes')
        check(event['forecast']==record['forecast'][n-8],'raw forecast')
        rows.append([x,y])
        reserve=[s for s in slots if (full[s]>>x&1)==(y^(case==1))]
        active=[s for s in active if (full[s]>>x&1)==(y^(case==1))]
    check(report['data']==[[word(x,int(i>=8)),y] for i,(x,y) in enumerate(rows)],'paid forms')
    return len(log)


if __name__=='__main__':
    path=Path('work/.cache/panel')
    checks=[verify(json.loads((path/f'live1000-{case}.json').read_bytes()),
                   (path/f'{case}.full').read_bytes()) for case in range(16)]
    print(json.dumps(dict(traces=len(checks),decisions=sum(checks))))
