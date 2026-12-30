import lzma,base64,json,sys
from pathlib import Path
def unpack(prefix):
    return lzma.decompress(base64.b64decode(''.join(p.read_text() for p in sorted(Path('.').glob(prefix+'[0-9][0-9].txt')))))
def pack(prefix,data):
    s=base64.b64encode(lzma.compress(data)).decode()
    for i in range(0,len(s),36000):
        f=prefix+str(i//36000).zfill(2)+'.txt'
        part=s[i:i+36000]
        with open(f,'x') as stream:
            stream.write('\n'.join(part[j:j+100] for j in range(0,len(part),100))+'\n')
        print(f,len(part))
    if data!=unpack(prefix):
        raise ValueError('archive mismatch')
if __name__=='__main__':
    pack(sys.argv[1],b''.join(Path(f).read_bytes() for f in sys.argv[2:]))
