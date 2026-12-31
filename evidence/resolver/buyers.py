"""Compare actual choices, pre-reply probabilities and identical-path audit."""
from statistics import mean
import json
import gzip
import sys
from .result import BUYERS,report
from .collect import ROOT,read,file
from .acquire import NAMES
from work.route import canonical,commit_once,require,digest
from changeover.result import timing


def combined():
    data=report(BUYERS+NAMES)
    commit_once(ROOT/'acquisition.json',canonical(data)+b'\n')
    print(data['methods'],data['contrasts'],data['radius'])
    for b in NAMES:
        print(b,data['bills'][b]['buy'])
        for m in ('live','all_initial','challenge','project','cut'):
            print(m,*(round(data['table'][b+'-'+m][k]['q'][i]*100,3)
                  for k in ('Choose','Revise') for i in (0,2)))


def details():
    stats={}
    for name in NAMES:
        small=json.loads(gzip.decompress(file('compact',name).read_bytes()))
        stats[name]={(r['g'],r['k']):r['data'] for r in small['cases']}
        require(small['source']==digest(file('tapes',name).read_bytes()),'archives')
    replay=read('replay','earned')
    result={b:[] for b in NAMES}
    for b in NAMES:
        for (g,k),d in stats[b].items():
            if b=='earned':
                r=replay[g,k]
                require(d['sha']==r['sha'] and r['requests']==32,'nonidentical')
            decisions=d['events'][1:]
            changes={}
            for i,tag in enumerate(NAMES):
                other=stats[tag][g,k]
                first=next((j+1 for j,(u,v) in enumerate(zip(d['x'],other['x'])) if u!=v),None)
                end=32 if first is None else first-1
                require(d['y'][:end]==other['y'][:end],'unequal route tape')
                disagree=[z['choice'][i][0]!=z['index'] for z in decisions]
                brier=[(v-z['forecast'][i])**2 for v,z in zip(d['y'][1:],decisions)]
                changes[tag]=dict(first=first,changed=sum(disagree),through16=sum(disagree[:15]),
                        last8=sum(disagree[-8:]),brier=[mean(brier[:15]),mean(brier[15:])])
            result[b].append(dict(g=g,k=k,changes=changes))
    out=dict(decisions=result,identity=timing(r['cost'] for r in replay.values()),
             sources={file(a,b).name:digest(file(a,b).read_bytes()) for a,b in
                      [('compact',t) for t in NAMES]+[('replay','earned')]})
    commit_once(ROOT/'buyer_comparison.json',canonical(out)+b'\n')
    print(out['identity'])
    for b,items in result.items():
        for i in NAMES:
            vals=[v['changes'][i] for v in items]
            print(b,i,sum(t['changed'] for t in vals),sum(t['through16'] for t in vals),
                  sum(t['last8'] for t in vals),list(map(mean,zip(*(v['brier'] for v in vals)))))


if __name__=='__main__':
    {'combined':combined,'details':details}[sys.argv[1]]()
