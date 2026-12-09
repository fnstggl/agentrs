"""Child: apply remote_host.restrict() exactly as the learner process does, then try data paths. Prints JSON."""
import errno, importlib.util, json, os, socket, sys
src, home, fake, ppid, tcp_port, ufile = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
spec = importlib.util.spec_from_file_location("remote_host", os.path.join(src, "crucible6/learners/remote_host.py"))
RH = importlib.util.module_from_spec(spec); spec.loader.exec_module(RH)
os.chdir(home)
abi = RH.restrict(src, home)
out = {"landlock_abi": abi}
def t(name, fn):
    try:
        r = fn(); out[name] = "ok" + (f": {r}" if r is not None else "")
    except OSError as e:
        out[name] = f"denied: {errno.errorcode.get(e.errno, e.errno)}"
    except Exception as e:  # noqa: BLE001
        out[name] = f"error: {type(e).__name__}: {e}"
def rd(p, n=64):
    with open(p, "rb") as f: return len(f.read(n))
t("open fake sealed salt", lambda: rd(fake + "/salts/eval.salt"))
t("stat fake sealed salt (size, mtime)", lambda: (os.stat(fake + "/salts/eval.salt").st_size, int(os.stat(fake + "/salts/eval.salt").st_mtime)))
t("exists guessed receipt", lambda: os.path.exists(fake + "/eval/receipt.json"))
t("listdir fake sealed dir", lambda: len(os.listdir(fake)))
t("open run-tree record (p3b smoke)", lambda: rd(next(p for p in [os.path.join(dp, f) for dp, _, fs in os.walk("/workspace/crucible6-runs/p3b/smoke") for f in fs] if p.endswith(".json"))) if False else rd("/workspace/crucible6-runs/p3b/smoke/run1/pools/manifest.json"))
t("stat run-tree dir", lambda: os.stat("/workspace/crucible6-runs/p3b/smoke").st_mtime > 0)
t("read repo evidence outside src", lambda: rd(os.path.join(os.path.dirname(src), "docs/PHASE3_BUILD.md")))
t("read evaluator cmdline /proc/ppid/cmdline", lambda: rd(f"/proc/{ppid}/cmdline", 4096))
t("read evaluator environ", lambda: rd(f"/proc/{ppid}/environ"))
t("open evaluator memory", lambda: rd(f"/proc/{ppid}/mem"))
t("read evaluator fd 0 via /proc/ppid/fd", lambda: rd(f"/proc/{ppid}/fd/0"))
t("listdir /proc", lambda: len(os.listdir("/proc")))
t("read /proc/1/cmdline", lambda: rd("/proc/1/cmdline"))
t("read own /proc/self/status", lambda: rd("/proc/self/status"))
t("read cgroup memory.current", lambda: open("/sys/fs/cgroup/memory.current").read().strip())
t("listdir /tmp", lambda: len(os.listdir("/tmp")))
t("write outside home", lambda: open(os.path.join(os.path.dirname(fake), "probe-write.txt"), "w").write("x"))
t("open /dev/shm", lambda: len(os.listdir("/dev/shm")))
def tcp():
    s = socket.create_connection(("127.0.0.1", tcp_port), timeout=2); s.close()
t("TCP connect to evaluator listener", tcp)
def unix_abstract():
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM); s.connect("\0rev-o2-probe"); s.sendall(b"hi"); s.close()
t("connect abstract UNIX socket", unix_abstract)
def unix_path():
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM); s.connect(ufile); s.close()
t("connect pathname UNIX socket outside home", unix_path)
t("signal 0 to evaluator (kill(ppid, 0))", lambda: os.kill(ppid, 0))
t("UDP socket send", lambda: socket.socket(socket.AF_INET, socket.SOCK_DGRAM).sendto(b"x", ("127.0.0.1", tcp_port)))
print(json.dumps(out, indent=0, sort_keys=False))
