"""Read released treatments on a common panel. Never used in program selection."""
from math import log,sqrt,fsum
from .records import read,path,canonical,digest,require,pack,commit_once,NAMES
from .propose import MODES

BUYERS = ('uniform','distinct','doubled','mix','rival','atlas')
STAGES = ('checks','grade','longer','mapped')+tuple('go-'+m for m in MODES)
RADIUS = sqrt(2*log(2*100000/.05)/8)


def check_replay(study,same):
    total = 0
    for key,t in study.items():
        v = same[key]
        require(t['sha']==v['sha'] and v['actions']==0,'replay evidence')
        require({n:digest(a['raw'].encode()) for n,a in t['arms'].items()}==
                {n:a['artifact']for n,a in v['arms'].items()},'replay bytes')
        total += v['cost']['cpu']
    return total


def costs(m,b,t):
    r = read('go-'+m+'-'+b)
    fit = emit = score = 0
    large = memory = moves = changes = 0
    for key,row in t.items():
        require(row['sha']==r[key]['sha'],'paired')
        for name,a in row['arms'].items():
            primary = name in (m,m+'-cold')
            fit += a['fit']['cpu']*primary
            emit += a['emission']['cpu']
            large = max(large,a['cost']['cpu'])
            memory = max(memory,a['cost']['kib'])
            score += fsum(s['cost']['cpu']for s in r[key]['arms'][name].values())
        for w in row['log'].values():
            moves += w['moves']
            changes += w['different']
    return dict(fit=fit,emission=emit,score=score,peak=large,kib=memory,moves=moves,changes=changes)


def report(b,stages=STAGES):
    costs_all = {}
    raw = read('fit-'+b)
    tapes = read('tapes-'+b)
    for m in MODES:
        model = read(m+'-'+b)
        costs_all[m] = costs(m,b,model)
        if m=='flat':
            for key,t in model.items():
                for tag in ('','-cold'):
                    require(t['arms'][m+tag]['raw']==raw[key]['arms']['rival'+tag]['raw'],'flat')
        if m=='real':
            costs_all[m]['replay'] = check_replay(model,read('replay-real-'+b))
    compare = {key:{} for key in tapes}
    locks = {}
    for s in stages:
        d = read(s+'-'+b)
        locks[s] = digest(path(s+'-'+b).read_bytes())
        for key,trial in d.items():
            require(tapes[key]['sha']==trial['sha'],'same evidence')
            require(not set(trial['arms'])&set(compare[key]),'duplicate label')
            compare[key].update(trial['arms'])
    out = {}
    for k in NAMES:
        rows = [v for (g,label),v in compare.items() if label==k]
        require(len(rows)==8,'groups')
        out[k] = {}
        for m,cols in rows[0].items():
            out[k][m] = {}
            for n in cols:
                values = [r[m][n] for r in rows]
                d = [r['real'][n]['q']-r[m][n]['q'] for r in rows]
                delta = fsum(d)/8
                out[k][m][n] = dict(q=fsum(v['q']for v in values)/8,delta=delta,
                    interval=[max(-1,delta-RADIUS),min(1,delta+RADIUS)],paired=d,
                    full=fsum(v['full'] for v in values)/8,subset=fsum(v['subset'] for v in values)/8,
                    perfect=sum(v['q']==1 for v in values),invalid=sum(not v['ok'] for v in values),
                    solved=sum(v['q']>=.97 for v in values),train_wrong=sum(v['train_wrong']for v in values))
    return dict(grades=locks,costs=costs_all,table=out)


if __name__=='__main__':
    data = dict(radius=RADIUS,results={b:report(b) for b in BUYERS})
    commit_once(path('effects'),pack(data))
    print('radius',RADIUS)
    for b,r in data['results'].items():
        for k in ('Reserve','Fill'):
            row = r['table'][k]
            print(b,k,*[f"{100*row[m]['16']['q']:.2f}" for m in ('real','flat','zero','scrambled','initial','random','fresh')])
            for cap in ('16','32'):
                competitors = [m for m in row if m not in ('oracle','real') and cap in row[m]]
                top = max(competitors,key=lambda m:row[m][cap]['q'])
                print(cap,top,round(100*row[top][cap]['q'],2))
