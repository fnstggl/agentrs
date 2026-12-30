"""Pack public synthetic records and reopen them without loading Python objects."""
import base64
import hashlib
import json
import lzma
from pathlib import Path

HERE = Path(__file__).parent / "data"
FILES = ("approval1","panel1","group1","group2","final1","final2","reuse")
LABELS = ("transfer","eight","decisions","lesions","live")
def collect(folder, historical=False):
    path = Path(folder)
    result = {}
    files = FILES if historical else ("panel1","final1","final2","reuse")
    for name in files + LABELS:
        data = path / name / 'units.jsonl' if name in files else path / (name+'.jsonl')
        with data.open() as stream:
            result[name] = list(map(json.loads,stream))
    return result

def pack(path):
    path=Path(path)
    dataset=collect(path,True)
    manifests={d:json.loads((path/d/'manifest.json').read_text()) for d in FILES if d!='reuse'}
    info={d:json.loads((path/d/'runtime.json').read_text()) for d in FILES+
           ('p2credit','p2fixed','p2learned','p2planning','p2shuffled')}
    info['live']=(path/'live.log').read_text().splitlines()
    raw=json.dumps(dataset,separators=(',',':'),allow_nan=False).encode('ascii')
    blob=base64.b64encode(lzma.compress(raw,preset=6)).decode('ascii')
    HERE.mkdir(exist_ok=False)
    parts=[blob[i:i+60000] for i in range(0,len(blob),60000)]
    for i,s in enumerate(parts):
        (HERE/f'{i:03}.xz.b64').write_text(s+'\n')
    (HERE/'manifest.json').write_text(json.dumps(dict(
        sha256=hashlib.sha256(raw).hexdigest(),parts=len(parts),size=len(raw),
        records={d:len(rows) for d,rows in dataset.items()},runtime=info,
        arm_order={k:v['arms'] for k,v in manifests.items()}),indent=2)+'\n')

def load():
    manifest=json.loads((HERE/'manifest.json').read_text())
    paths=sorted(HERE.glob('*.xz.b64'))
    if [p.name for p in paths]!=[f'{i:03}.xz.b64' for i in range(manifest['parts'])]:
        raise ValueError("unexpected chunks")
    blob=base64.b64decode(''.join(p.read_text().strip() for p in paths),validate=True)
    d=lzma.LZMADecompressor(memlimit=128<<20)
    raw=d.decompress(blob,max_length=40<<20)
    if (not d.eof or d.unused_data or len(raw)!=manifest['size'] or
            hashlib.sha256(raw).hexdigest()!=manifest['sha256']):
        raise ValueError("archive integrity")
    data=json.loads(raw)
    if {k:len(v) for k,v in data.items()}!=manifest['records']:
        raise ValueError("record count mismatch")
    return data
