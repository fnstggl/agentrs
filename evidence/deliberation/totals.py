from audit import *

def exact(r,t):
    # A two-row test [0,x] is a complete invariant here. It reveals whether
    # each possible input shares the anchor's cell, modulo global exchange.
    # With identical update equations, matching the partition proves equality
    # by induction on stream length.
    pairs=[[0,i] for i in range(1024)]
    return answers(r,pairs)==answers(r,pairs,t)

def summary(rows):
    print('count',len(rows),'readings',len(rows)*1152,'sequences',len(rows)*96)
    for name in rows[0]['scores']:
        a,b=np.sum([r['scores'][name] for r in rows],0)
        solved=sum(exact(r,0 if name in ('cut16','cut32') else r['trees'][name]) for r in rows)
        c=sum(sum(e is not None and not e['stop'] for e,_,_ in r['logs'][name]['events']) for r in rows) if name in rows[0].get('logs',{}) else '-'
        print(f'{name:10} {a:6} {100*a/1152/len(rows):7.3f} {b:4} {solved:2} {c}')

if __name__=='__main__':
    blocks=load_data('proofs')
    rows=[r for b in blocks for r in b['rows']]
    change=[r for r in rows if 'recipient' in r]
    kept=[r for r in rows if 'recipient' not in r]
    print('arm correct pct sequences equivalent premiums')
    summary(change)
    summary([r['recipient'] for r in change])
    print('keep and relabel, minimum over all arms',min(v[0] for r in kept for v in r['scores'].values()))
    for k in ('switch','range'):
        print(k)
        sub=[r for r in change if r['kind']==k]
        for n in ('live','cover','passive','cold32'):
            print(n,sum(r['scores'][n][0] for r in sub))
        for n in ('none','intact','wrong'):
            print(n,sum(r['recipient']['scores'][n][0] for r in sub))
    print('block totals')
    for b in blocks:
        sub=[r for r in b['rows'] if 'recipient' in r]
        print(b['seed'],*[sum(r['scores'][n][0] for r in sub) for n in ('live','blind','cover')],
            *[sum(r['recipient']['scores'][n][0] for r in sub) for n in ('none','intact','wrong')])
    for name in ('live','cover','cold16','cold32','optimal16','optimal32'):
        print(name,'CPU subtotal seconds',round(sum(r['clock'][name] for r in rows),4))
    for n,m in [('intact','none'),('wrong','none')]:
        print(n,'vs',m,Counter(int(np.sign(r['recipient']['scores'][n][0]-r['recipient']['scores'][m][0])) for r in change))
    for n in ('live','blind','sever','vote','force'):
        print('distinct tapes vs live',n,sum([e[1] for e in r['logs'][n]['events']]!=[e[1] for e in r['logs']['live']['events']] for r in change))
