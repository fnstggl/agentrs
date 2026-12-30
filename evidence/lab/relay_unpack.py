"""Losslessly split the published receipts for audit. No overwrites."""
import base64
import gzip
import json
import sys
from pathlib import Path


def unpack(to):
    to.mkdir()
    rows=gzip.decompress(base64.b64decode(b''.join(
        Path(f'relay_fixed.gz.b64.{i:02}').read_bytes() for i in range(4))))
    records=rows.splitlines(keepends=True)
    bills=Path('relay_fixed_bills.jsonl').read_bytes().splitlines(keepends=True)
    assert len(records)==576 and len(bills)==32
    for j,b in enumerate(bills):
        ident=600+j
        group=records[j*18:(j+1)*18]
        assert all(json.loads(line)['history']==ident for line in [b]+group)
        (to/f'{ident}.bill').write_bytes(b)
        (to/f'{ident}.jsonl').write_bytes(b''.join(group))


if __name__=='__main__':
    unpack(Path(sys.argv[1]))
