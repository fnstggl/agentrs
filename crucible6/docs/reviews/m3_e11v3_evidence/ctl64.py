"""Jail-disabled control: allocation of ONE file grown to 64 MiB (the default slot size at B = 1 GiB) by appends.
Capped: one file at a time, <= 64 MiB data (+ its preallocation), deleted after each pattern."""
import json, os, sys
d = sys.argv[1]; L = 64 << 20; out = {}
for name, chunk, per_open in (("open_fd_64KiB", 65536, None), ("reopen_each_64KiB", 65536, 1), ("open_fd_4KiB", 4096, None)):
    p = os.path.join(d, "f.bin"); open(p, "wb").close(); mx = 0; samples = []
    if per_open is None:
        fd = os.open(p, os.O_WRONLY | os.O_APPEND)
        while os.fstat(fd).st_size < L:
            os.write(fd, b"\1" * chunk); b = os.fstat(fd).st_blocks * 512; mx = max(mx, b)
        os.close(fd)
    else:
        while os.lstat(p).st_size < L:
            fd = os.open(p, os.O_WRONLY | os.O_APPEND); os.write(fd, b"\1" * chunk)
            mx = max(mx, os.fstat(fd).st_blocks * 512); os.close(fd)
    out[name] = {"size": os.lstat(p).st_size, "max_alloc": mx, "alloc_after_close": os.lstat(p).st_blocks * 512,
                 "max_ratio": round(mx / L, 4)}
    os.unlink(p)
json.dump(out, sys.stdout, indent=1)
