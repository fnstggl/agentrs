"""Link retained graphs to nomination index, practice and recorded replay."""
from collections import Counter
from itertools import product
from pathlib import Path
import json
import sys
if __package__:
    from . import joint_history as h
else:
    import joint_history as h
s=h.s
require=s.require
SHAPES=[[0],[1,2,4,8],[3,12],[5,10],[6,9],[7,11,13,14],[15]]
WORLD=[(False,list(t)) for cls in SHAPES for t in product(cls,repeat=5)]+[(True,[15]*5)]
CODES=[i for i,q in enumerate(SHAPES) for _ in range(len(q)**5)]+[7]
ENDS=[CODES.index(i) for i in range(8)]


def point(row,i):
    shift,masks=WORLD[i]
    require(shift is row['shift'] and masks==row['masks'],'winning program')


def source(folder,tag,buyer):
    records=json.loads((folder/f'{tag}-{buyer}-setup.json').read_bytes())
    require(records and all(d['detail']==records[0]['detail'] for d in records),'setup identity')
    r=records[0]['detail']
    require(r['structures']==len(WORLD) and r['groups']==SHAPES and r['ends']==ENDS
            and r['integration']==2048 and r['proposals']==s.sha(WORLD)
            and r['setup_bytes']==2147*(89*2+2049*8),'catalog setup')
    return dict(count=len(records),structure=s.sha(r),**h.timing(v['cost'] for v in records))


def bound(model,method,base,n,x,y):
    info=model['info']
    i=info['index']
    require(type(i) is int and 0<=i<2147,'program index')
    point(model,i)
    ok=h.eligible(model['cost'])
    if method in ('cut','sham','restore'):
        require(info['base']==base['hash'] and i==base['info']['index'],'paired program')
        ok=ok and h.eligible(base['cost']) and model['cost']['cpu']+base['cost']['cpu']<=10
    else:
        require(info['bank']==2147 and info['goals']==2048 and len(info['masses'])==8
                and len(info['rank_masses'])==8,'candidate schema')
        require(len(info['forecasts'])==(n if method=='live' else 0),'forecasts')
        for j,ev in enumerate(info['forecasts']):
            payload={k:v for k,v in ev.items() if k!='before'}
            require(ev['n']==j and ev['before']==s.sha([x[:j+1],y[:j],payload])
                    and 0<=ev['p']<=1,'prefix statement')
    return ok


def genealogy(folder,buyer):
    rows=h.read(folder,'learned',buyer)
    tapes=h.read(folder,'tapes',buyer)
    identity=h.read(folder,'identity',buyer)
    grade=h.read(folder,'grade-learned',buyer)
    training=json.loads((folder/'learning.json').read_bytes())
    setups={tag:source(folder,tag,buyer) for tag in ('learned','identity')}
    require(len({u['structure'] for u in setups.values()})==1,'replayed setup')
    costs=[]
    records={k:{n:Counter() for n in ('16','32')} for k in s.LAWS}
    for (g,k),r in rows.items():
        t=tapes[g,k]
        c=identity[g,k]
        x,y=h.check_tape(t)
        h0=g-s.GROUPS.start
        require(t['sha']==c['sha']==r['sha'] and training[h0]['h']==h0
                and s.sha(training[h0])==c['practice']==r['practice'],'training source')
        a=r['arms']
        live=a['live']
        require(live['16']['info']['forecasts']==live['32']['info']['forecasts'][:16],
                'unavailable answer')
        target=s.site(g,k)
        j=WORLD.index((bool(target.shift),list(target.masks)))
        for cap,m in live.items():
            replay=c['checks'][cap]
            body={k:v for k,v in m.items() if k not in ('prefix','cost','within')}
            require(replay['hash']==m['hash'] and replay['digest']==s.sha(body),'replay hash')
            costs.append(replay['cost'])
            for arm,locks in a.items():
                require(bound(locks[cap],arm,m,int(cap),x,y) is locks[cap]['within'],
                        'reported eligibility')
            rec=records[k][cap]
            info=m['info']
            correct=info['index']==j
            retained=CODES[j] in info['pair'] or j>=2145
            require(retained or not correct,'nomination')
            rec['eligible_target']+=int(retained)
            for tag in (('16','frozen') if cap=='16' else ('32',)):
                q=grade[g,k]['arms']['live'][tag]['q']
                rec[tag+'_eligible_loss_sum']+=(1-q)*retained
                rec[tag+'_eligible_pass']+=int(retained and q>=.97)
                rec[tag+'_lost_loss_sum']+=(1-q)*(not retained)
                rec[tag+'_lost_pass']+=int(not retained and q>=.97)
            rec['target']+=int(correct)
            rec['other_orientation']+=int(not correct and CODES[j]==CODES[info['index']])
            rec['other_shape']+=int(CODES[j]!=CODES[info['index']])
            rec['no_change']+=int(info['index']==2145)
            rec['pooled_diff_full']+=int(a['pooled'][cap]['raw']!=a['full'][cap]['raw'])
            rec['pooled_diff_live']+=int(a['pooled'][cap]['raw']!=m['raw'])
            rec['uniform_diff_live']+=int(a['uniform'][cap]['raw']!=m['raw'])
    return dict(setups=setups,identity=s.sha(list(identity.values())),replay=h.timing(costs),
                replay_count=len(costs),binding=records)


if __name__=='__main__':
    root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('joints')
    print(s.canonical({b:genealogy(root,b) for b in sys.argv[2:] or s.BUYERS}).decode())
