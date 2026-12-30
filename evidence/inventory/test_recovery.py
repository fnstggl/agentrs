"""Resume a real unit after a clean subprocess dies before logging its receipt."""
from pathlib import Path
import json
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from .reuse import anonymize
from .study import ROOT
from .summary import read,summarize
from work.route import canonical,commit_once,digest


class Recovery(TestCase):
    def test_resume(self):
        worker="""
import os,sys,json
from pathlib import Path
from inventory.study import execute
from work.route import canonical,commit_once,digest
root=Path(sys.argv[1])
out=root/'raw.json'
if not out.exists():
    commit_once(out,canonical(execute(20,'return')))
    if sys.argv[2]=='stop':
        os._exit(75)
    for x in ('cpu','wall','peak'):
        assert x not in json.loads(out.read_bytes())
else:
    if sys.argv[2]!='resume':
        raise ValueError('unexpected prior work')
commit_once(root/'receipt',canonical(dict(sha=digest(out.read_bytes()),cost=448)))
"""
        with TemporaryDirectory() as d:
            root=Path(d)
            execute=lambda phase:subprocess.run([sys.executable,'-c',worker,d,phase]).returncode
            self.assertEqual(execute('stop'),75)
            self.assertFalse((root/'receipt').exists())
            expected=read('rows')[0]
            raw=canonical({k:v for k,v in expected.items() if k not in ('cpu','wall','peak','child')})
            self.assertEqual((root/'raw.json').read_bytes(),raw)
            stamp=(root/'raw.json').stat().st_mtime_ns
            for _ in range(2):
                self.assertEqual(execute('resume'),0)
                self.assertEqual(json.loads((root/'receipt').read_bytes()),dict(sha=digest(raw),cost=448))
                self.assertEqual(stamp,(root/'raw.json').stat().st_mtime_ns)
            with self.assertRaises(ValueError):
                commit_once(root/'raw.json',raw[:-1])

    def test_anonymous(self):
        for row in read('extended'):
            if row['kind'] in ('spend','return'):
                a=row['trees']['expanded']
                renamed=[int(f'{m:08b}'[::-1],2) for m in a[:5][::-1]]+[a[-1]]
                self.assertEqual(anonymize(a),anonymize(renamed))

    def test_summary(self):
        self.assertEqual(canonical(summarize()),canonical(json.loads((ROOT/'summary.json').read_bytes())))
