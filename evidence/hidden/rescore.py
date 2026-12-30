from audit import HERE, world, check, grade, json
for line in (HERE/'refined.jsonl').read_text().splitlines():
    r=json.loads(line)
    i,k,n=r['id'],r['kind'],r['n']
    env=world(i,k)
    rows=[[w,env[1](w)] for w in env[2][:n]]
    result=grade(env,r['raw'],rows)
    if r['raw']:
        check(result['fit']==n)
    print(json.dumps(dict(id=i,kind=k,n=n,**result)))
