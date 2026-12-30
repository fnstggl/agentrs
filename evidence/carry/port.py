"""Build a local CPU-only subset from checked, pinned files. No network, no campaign dispatcher."""
import hashlib,sys,subprocess
from pathlib import Path
BLOBS={"ex/twins":"8637f2a955b1eed4a10e37762b11682eee493918","ex/nested":"b33a859e18519b270aabf249b9d71f3e98613d42","ex/parts":"5e8e96371c80169f4cb2e123debaa267140e98e7","ex/carried":"f795490213af1203fdccfd645ae501ee098e4f54","ex/refined":"b7364f4d459ba17d47547e6953c7ee41ff578ea6","src/bank":"53705973ff799da16e1240e135e0fd90f0b4b916","src/inventor":"ba1ac14924d60771d8dd334063576d4b92b7eb80","src/forge":"fc0473f11254e11fd2c3339fc12f786e6949bc1d","src/solve":"ab6a687e61dccb09ea12b94e1ff6c95d9f8a7197","src/episode":"cb6464e6e28f5eadfbed5d337137b22e4ce2b815","src/compose":"dfbe161bc52763a62a8c87d647d2343e40a6ebeb","src/tables":"b9b83254e62f85237ea9d3f49c7ded939a8ce7aa","src/stopping":"53b1e5685a7170f9af9e2b095fcce86fb520a06a"}
ROOT=Path(__file__).resolve().parent
# Only the real wave path used here. Hard-coded CUDA device strings become CPU.
RANGES={
 'SO':('src/solve','19 47:79'),
 'TB':('src/tables','23:29 43:44'),
 'I':('src/inventor','21:22 106 278:285'),
 'BK':('src/bank','21:30 49:56 78:96'),
 'FO':('src/forge','20:95 176:214'),
 'CO':('src/compose','11:56'),
 'ST':('src/stopping','12:76'),
 'E':('src/episode','420:423 427 431:433 487:491'),
 'F':('ex/refined','14:29 39:42 52:77'),
 'CA':('ex/carried','26:49 100:111 181:198'),
 'PA':('ex/parts','22:23 27:60 69:109 162:205'),
 'NS':('ex/nested','22:57 96:145'),
 'TW':('ex/twins','40:41 77:359')
}

def build(source,dest):
    dest.mkdir(exist_ok=True)
    header="""from __future__ import annotations
import torch, copy, math, numpy as np
from torch.overrides import TorchFunctionMode
from types import SimpleNamespace
from dataclasses import dataclass
"""
    for name,(key,ranges) in RANGES.items():
        prefix='swm/experiments/swm3/v3/' if key.startswith('ex/') else 'swm/src/swm2/v3gpu/'
        file=key.split('/')[1]+'.py'
        path=source/prefix/file
        if not path.exists():
            path=source/(key+'.py')
        raw=path.read_bytes()
        assert hashlib.sha1(('blob %d\0'%len(raw)).encode()+raw).hexdigest()==BLOBS[key],key
        if name=='TW':
            patched=subprocess.run(['patch','--batch','--fuzz=0','-s','-o','-',str(path),str(ROOT/'increment.patch')],
                                   check=True,capture_output=True).stdout.decode()
            lines=patched[:patched.index('@torch.no_grad()\ndef answered(')].splitlines()
            ranges='40:41 77:'+str(len(lines))
        else:
            lines=raw.decode().splitlines()
        body=[]
        for r in ranges.split():
            t=list(map(int,r.split(':')))
            body.extend(lines[t[0]-1:t[-1]])
        program=header+'\n'.join(body).replace('"cuda"','"cpu"').replace('from . import compose as CO','import CO').replace('from . import stopping','import ST as stopping')+'\n'
        compile(program,name,'exec')
        (dest/(name+'.py')).write_text(program)
        header+='import '+name+'\n'
if __name__=='__main__':
    build(Path(sys.argv[1]),Path(sys.argv[2]))
