"""Source separation for audited policies. This is not an untrusted-code sandbox."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
from select import select
import shutil
from subprocess import Popen,PIPE
import sys
from tempfile import TemporaryDirectory
from .schema import dump,load,Decision,LIMIT,require

HERE=Path(__file__).resolve().parent


class Pipe:
    def __init__(self, weights):
        self.config=json.dumps([w.tolist() for w in weights],separators=(',',':'),allow_nan=False)
        self.bytes=0

    def __enter__(self):
        with ExitStack() as stack:
            cwd=Path(stack.enter_context(TemporaryDirectory()))
            for name in ('schema.py','fixture_policy.py'):
                shutil.copyfile(HERE/name,cwd/name)
            env={k:'1' for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')}
            self.worker=stack.enter_context(Popen([sys.executable,'-I','-B','fixture_policy.py'],
                          cwd=cwd,env=env,stdin=PIPE,stdout=PIPE))
            stack.callback(self.worker.kill)
            self.isolated=self.request(self.config)=='isolated'
            require(self.isolated)
            self.stack=stack.pop_all()
        return self

    def request(self,s):
        raw=s.encode('ascii')+b'\n'
        require(len(raw)<=LIMIT)
        self.worker.stdin.write(raw)
        self.worker.stdin.flush()
        require(select([self.worker.stdout],[],[],15)[0])
        line=self.worker.stdout.readline(LIMIT+1)
        require(len(line)<=LIMIT and line.endswith(b'\n'))
        self.bytes+=len(line)+len(raw)
        return line.decode('ascii').rstrip()

    def choose(self,v):
        s,p,self.logits=json.loads(self.request(dump(v)))
        d=load(s,Decision)
        d.check(v)
        return d,p

    def export(self,v):
        return json.loads(self.request(dump(v)))

    def __exit__(self,*args):
        self.stack.close()
