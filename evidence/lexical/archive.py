"""Save lossless JSON receipts in compact text. Does not modify originals."""
from pathlib import Path
import base64,json,lzma
from panel import HERE,MODES,jobs,require


def pack(files,prefix):
    raw=json.dumps({f:(HERE/f).read_text() for f in files},separators=(',',':')).encode()
    data=base64.b64encode(lzma.compress(raw)).decode()
    pieces=[]
    for i in range(0,len(data),36000):
        file=HERE/f'{prefix}{i//36000}.txt'
        txt=data[i:i+36000]
        with file.open('x') as out:
            out.write('\n'.join(txt[j:j+100] for j in range(0,len(txt),100))+'\n')
        pieces.append(file)
    require(unpack(pieces)=={f:(HERE/f).read_text() for f in files})
    print([p.name for p in pieces],len(raw),len(data))


def unpack(files):
    return json.loads(lzma.decompress(base64.b64decode(''.join(f.read_text() for f in files))))


if __name__=='__main__':
    pack([f'{name}{b}{mode}.json' for name,b,_ in jobs() for mode in MODES]+['grades.jsonl'],'receipts')
