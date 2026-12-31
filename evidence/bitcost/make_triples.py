"""Print experiment menu to stdout and setup charges to stderr."""
import hashlib
import json
import resource
import subprocess
import sys
import time


def canonical(data):
    return json.dumps(data,separators=(',',':'),sort_keys=True)


def create(binary):
    start=time.monotonic()
    out={}
    scripts=simulations=0
    for code,law in enumerate(('Delta','Trend')):
        out[law]={}
        for m in range(1,6):
            p=subprocess.run([binary,str(m),str(code)],capture_output=True,text=True,check=True)
            trials,evaluations=map(int,p.stderr.split())
            scripts+=trials
            simulations+=evaluations
            rows=p.stdout.splitlines()
            table={'first':list(map(int,rows[0].split()[1:])),'after':{}}
            for row in rows[1:]:
                k,n,lost,*word=map(int,row.split())
                if lost or n<1 or len(word)!=10:
                    raise ValueError('collision')
                table['after'][str(10+2*k)]=word
            out[law][str(m)]=table
    raw=canonical(out)+'\n'
    stats=resource.getrusage(resource.RUSAGE_CHILDREN)
    print(canonical(dict(trials=scripts,evaluated_blocks=simulations,evaluated_tokens=10*simulations,
                         sha256=hashlib.sha256(raw.encode()).hexdigest(),bytes=len(raw),
                         cpu=stats.ru_utime+stats.ru_stime+time.process_time(),
                         peak_kib=max(stats.ru_maxrss,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                         wall=time.monotonic()-start)),file=sys.stderr)
    return raw


if __name__=='__main__':
    sys.stdout.write(create(sys.argv[1]))
