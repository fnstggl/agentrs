"""Capped control (1 MiB file): does an extent-size hint set by the file's creator suppress speculative EOF
preallocation on this filesystem? (candidate fix; FS_IOC_FSGETXATTR/FSSETXATTR)"""
import fcntl, json, os, struct, sys
d = sys.argv[1]; GET, SET, EXTSIZE = 0x801c581f, 0x401c5820, 0x800; out = {}
for hint in (None, 4096, 65536):
    p = os.path.join(d, "f.bin"); fd = os.open(p, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600); rec = {}
    if hint:
        buf = bytearray(28)
        try:
            fcntl.ioctl(fd, GET, buf); xf, ext, ne, pj, cow = struct.unpack("5I", buf[:20])
            struct.pack_into("5I", buf, 0, xf | EXTSIZE, hint, ne, pj, cow); fcntl.ioctl(fd, SET, buf)
            fcntl.ioctl(fd, GET, buf); rec["set"] = list(struct.unpack("5I", buf[:20])[:2])
        except OSError as e: rec["set"] = f"err {e.errno}"
    os.close(fd); mx = 0
    for reopen in (False, True):
        pass
    fd = os.open(p, os.O_WRONLY | os.O_APPEND)
    while os.fstat(fd).st_size < (1 << 20):
        os.write(fd, b"\1" * 65536); mx = max(mx, os.fstat(fd).st_blocks * 512)
    os.close(fd); mx2 = 0
    for _ in range(8):
        fd = os.open(p, os.O_WRONLY | os.O_APPEND); os.write(fd, b"\2" * 65536); mx2 = max(mx2, os.fstat(fd).st_blocks * 512); os.close(fd)
    rec.update(max_alloc_open_fd_1MiB=mx, max_alloc_reopen_to_1_5MiB=mx2, alloc_end=os.lstat(p).st_blocks * 512, size_end=os.lstat(p).st_size)
    out[str(hint)] = rec; os.unlink(p)
json.dump(out, sys.stdout, indent=1)
