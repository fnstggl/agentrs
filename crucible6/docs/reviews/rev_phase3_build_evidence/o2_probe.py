"""Parent: a stand-in sealed dir (0700/0600, under the reviewer's scratch), TCP and UNIX listeners, then the child."""
import json, os, socket, subprocess, sys, tempfile, threading
src = sys.argv[1]; base = sys.argv[2]
fake = os.path.join(base, "fake_sealed"); os.makedirs(fake + "/salts", exist_ok=True); os.chmod(fake, 0o700)
with open(fake + "/salts/eval.salt", "w") as f: f.write("0" * 64)
os.chmod(fake + "/salts/eval.salt", 0o600)
tcp = socket.socket(); tcp.bind(("127.0.0.1", 0)); tcp.listen(1); port = tcp.getsockname()[1]
ab = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM); ab.bind("\0rev-o2-probe"); ab.listen(1)
upath = os.path.join(base, "probe.sock")
if os.path.exists(upath): os.unlink(upath)
up = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM); up.bind(upath); up.listen(1)
got = []
def acc(s, tag):
    s.settimeout(20)
    try:
        c, _ = s.accept(); got.append(tag); c.close()
    except Exception: pass
for s, tag in ((tcp, "tcp"), (ab, "abstract"), (up, "pathname")):
    threading.Thread(target=acc, args=(s, tag), daemon=True).start()
home = tempfile.mkdtemp(prefix="rev-probe-home-", dir=base)
env = {"PATH": "/usr/bin:/bin", "HOME": home, "SECRET_TEST_SALT": "x" * 8}
r = subprocess.run([sys.executable, "-I", "-B", os.path.join(os.path.dirname(__file__), "o2_probe_child.py"), src, home, fake,
                    str(os.getpid()), str(port), upath], env=env, capture_output=True, text=True, timeout=120, close_fds=True)
print(r.stdout); print(r.stderr[-2000:], file=sys.stderr)
import time; time.sleep(1)
print(json.dumps({"listeners_accepted_from_child": got}))
