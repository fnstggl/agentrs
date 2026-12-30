"""Audit claims of equivalence and classify distinguishing witnesses."""
from audit import HERE, check, json, world, Program
from grade import canonical,source


def diagnose(raw,rows,path):
    # For these compiled graphs the last gather looks up the raw output.
    # Recover its address from the first register and optional split register.
    if not raw:
        return 'missing'
    if path is None:
        return 'exact'
    g=Program.load(raw)
    def trace(w):
        s=g.initial
        for x in map(int,w):
            yield s,x
            s,_=g.step(s,x)
    seen=set(a for w,_ in rows for a in trace(w))
    witness=list(trace(path))
    if witness[-1] not in seen:
        return 'new emission address'
    if any(a not in seen for a in witness):
        return 'new upstream address'
    return 'all addresses observed'


def summarize():
    records=[json.loads(line) for line in (HERE/'verified.jsonl').read_text().splitlines()]
    # A failed deployment cannot yield an ablation. Preserve zeros
    # in the scheduled denominator and report how many were missing.
    keys={(i,k,n,a) for i,k,n,a,_ in records}
    check(len(keys)==len(records)==474)
    for i,k,n,arm,res in records.copy():
        if arm=='live' and res['witness']=='missing':
            for name in ('cut','sham','restore'):
                check((i,k,n,name) not in keys)
                records.append([i,k,n,name,res])
    check(len(records)==480)
    print('deployments',sum(v[-1]['witness']!='missing' for v in records))
    groups={}
    for i,k,n,arm,res in records:
        groups.setdefault((k,n,arm),{})[i]=res
    for i in range(401,405):
        t=json.loads((HERE/f'teacher{i}.json').read_text())
        parts=dict(t['result']['learned'])
        truth=canonical(source(i))
        a=parts[t['bank'][0]]
        c=parts.get(truth)
        refinement=c and all(c[l]==c[r] for l in range(len(a)) for r in range(l) if a[l]==a[r])
        print('teacher',i,'correct quotient present',bool(c),'chosen refines it',refinement)
    for k in ('binary','ternary','keep','relabel'):
        for n in (16,32):
            for kind,cap,arm in groups:
                if (kind,cap)!=(k,n):continue
                g=groups[k,n,arm]
                check(len(g)==4)
                print(k,n,arm,sum(v['whole'] for v in g.values()),sum(v['bits'] for v in g.values()),
                      sum(v['witness'] is None for v in g.values()),sum(v['witness']=='missing' for v in g.values()))
            for a in ['sham','restore']:
                check(groups[k,n,'live']==groups[k,n,a])
        for i in range(401,405):
            p=json.loads((HERE/f'pilot{i}{k}.json').read_text())
            env=world(i,k)
            words=env[2][:8]+[e['w'] for e in p['active']['log']]+env[2][16:]
            for n in (16,32):
                raw=p['active']['raw']['live'] if n==16 else p['active']['more']['raw']
                r=groups[k,n,'live' if n==16 else 'active_revised'][i]
                result=diagnose(raw,[(w,env[1](w)) for w in words[:n]],r['witness'])
                print('witness',i,k,n,r['witness'],result,'cold clone',raw is not None and raw==p[f'at{n}']['cold']['raw'])


if __name__=='__main__':
    summarize()
