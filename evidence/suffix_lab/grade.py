"""Post-selection only. D01 frozen feature, fresh two-bin output fit."""
import sys,subprocess,json,hashlib
from pathlib import Path
from lab.merge_transducer import compile_table,predict

def grade(tables,data,words,truth):
    assets={name:compile_table(q) for name,q in tables.items()}
    p=subprocess.run([sys.executable,'-I','-B','-S',str(Path(__file__).with_name('child.py'))],
                     input=json.dumps([assets,data,words]),text=True,capture_output=True,check=True)
    out=json.loads(p.stdout)
    for name,row in out.items():
        results=row.pop('bits')
        h=row['head']
        assert [[h[y] for y in predict(tables[name],w)] for w in words]==results
        row.update(final=sum(a[-1]==b[-1] for a,b in zip(results,truth)),
                   whole=sum(tuple(a)==b for a,b in zip(results,truth)),
                   bits_right=sum(u==v for a,b in zip(results,truth) for u,v in zip(a,b)),
                   sha=hashlib.sha256(assets[name].encode()).hexdigest())
    return out
