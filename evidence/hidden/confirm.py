from audit import HERE, world, check, grade, json, Program
from grade import same_donor
import hashlib
from concurrent.futures import ThreadPoolExecutor


def jobs():
    for i in range(401,405):
        teacher=json.loads((HERE/f'teacher{i}.json').read_text())
        g=teacher['result']['g']
        check(same_donor(i,1,g))
        check(teacher['bank']==sorted([a for a,_ in teacher['result']['learned']],
                                      key=lambda a:(-len(set(a.split('/'))),a))[:1])
        for kind in ('binary','ternary','keep','relabel'):
            r=json.loads((HERE/f'pilot{i}{kind}.json').read_text())
            check((i,kind,teacher['bank'])==(r['id'],r['kind'],r['bank']))
            env=world(i,kind)
            _,f,words,_=env
            check(r['active']['log'][0]['models']==r['passive']['log'][0]['models'])
            for mode in ('active','passive'):
                s=r[mode]
                check(len(s['log'])==8)
                ws=words[:8]+[event['w'] for event in s['log']]+words[16:]
                check(len(set(ws))==32)
                if mode=='passive':
                    check(ws==words)
                for event,h in zip(s['log'],s['commits'],strict=True):
                    check(f(event['w'])==event['y'])
                    check(event['survive']==event['predictions'].count(event['y']))
                    before={k:v for k,v in event.items() if k not in ('survive','y')}
                    check(hashlib.sha256(json.dumps(before,separators=(',',':')).encode()).hexdigest()==h)
                data=[[w,f(w)] for w in ws]
                check(s['raw']['live']==s['raw'].get('restore'))
                for n in (16,32):
                    data_n=data[:n]
                    arms=dict(s['raw']) if mode=='active' else {'passive':s['raw']['live']}
                    if n==32:
                        arms[mode+'_revised']=s['more']['raw']
                    if mode=='active':
                        arms.update({k:v['raw'] for k,v in r['at16'].items()})
                        if n==32:
                            arms.update({k+'_new':v['raw'] for k,v in r['at32'].items()})
                    for arm,raw in arms.items():
                        yield (i,kind,n,arm,raw,data_n,env)


def worker(job):
    i,k,n,arm,raw,data,env=job
    result=grade(env,raw,data)
    if raw and ((n==16 and arm not in ('fixed','cut')) or
                (n==32 and (arm.endswith('_revised') or arm.endswith('_new') and arm!='fixed_new'))):
        check(result['fit']==n)
    return [i,k,n,arm,result]


if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=4) as ex:
        for row in ex.map(worker,jobs()):
            print(json.dumps(row,separators=(',',':')),flush=True)
