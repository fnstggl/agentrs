from unit_repair import oracle
from reopen import control
from inquire import weights
from itertools import product
from obligations import Program,compile_vm
import subprocess,sys,json,numpy as np

def run():
    x=np.array([[4,4],[6,2],[1,7],[8,5]],np.int32)
    y=np.array([oracle(w) for w in x.tolist()])
    result=control(x,y,oracle,weights())
    print(json.dumps(result),flush=True)
    if 'artifact' not in result:return
    g=result['genome']
    sign=result['fit'][result['parent']][-1]
    artifacts=[compile_vm(g,sign,k) for k in ['intact','cut','sham','restore']]
    assert artifacts[0]==result['artifact']==artifacts[-1]
    cases=[list(w) for w in product(range(9),repeat=4)]
    forecasts=json.loads(subprocess.run([sys.executable,'-IB','../deliberation/fresh.py'],
        input=json.dumps([artifacts,cases]),text=True,capture_output=True,check=True).stdout)
    print(json.dumps(dict(exact=[sum(a==oracle(w) for a,w in zip(out,cases)) for out in forecasts],total=len(cases))))
if __name__=='__main__':
    run()
