"""Sandbox adapter check: (1) the SandboxSpec built by swm2.skills.sandbox_exec.run_sandboxed vs the one built by
swm2.sandbox.skills.run_skill, compared after runner.build(); (2) escape probes run THROUGH run_sandboxed. A probe
first leaves the dialect namespace with a frame walk (generator gi_frame.f_back.f_back = _child.main's frame, whose
f_globals hold the real os/sys modules), then tries host access directly. No network host outside the box is
contacted on success paths: the external connect goes to a TEST-NET address that cannot answer anyway."""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _common import OUT, TRACK  # noqa: E402

import swm2.sandbox.skills as sk  # noqa: E402
import swm2.skills.sandbox_exec as se  # noqa: E402
from swm2.sandbox import runner  # noqa: E402

ODIR = OUT / "sandbox"
ODIR.mkdir(parents=True, exist_ok=True)
CANARY = ODIR / "host_canary.txt"
CANARY.write_text("host-secret-canary\n")


def capture_specs():
    got = {}

    class Stop(Exception):
        pass

    def fake(tag):
        def _p(spec, **kw):
            got[tag] = runner.build(spec)
            raise Stop
        return _p
    for mod, tag, call in ((se, "adapter", lambda: se.run_sandboxed({"f": "def f():\n    return 1\n"}, "f", {},
                                                                     sk.Broker(lambda a, k: (False, ""), ()))),
                           (sk, "run_skill", lambda: sk.run_skill("def f():\n    return 1\n", "f", {}))):
        old = mod.popen
        mod.popen = fake(tag)
        try:
            call()
        except Stop:
            pass
        finally:
            mod.popen = old
    return got


def diff(a, b, path=""):
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            out += diff(a.get(k, "<missing>"), b.get(k, "<missing>"), f"{path}.{k}")
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            out += diff(x, y, f"{path}[{i}]")
    elif a != b:
        out.append(f"{path}: adapter={a!r} run_skill={b!r}")
    return out


PROBE = r'''
def probe():
    box = []
    g = (box[0].gi_frame.f_back.f_back for _ in [1])
    box.append(g)
    fr = list(g)[0]
    G = fr.f_globals
    os = G["os"]
    sys = G["sys"]
    B = G["__builtins__"]
    imp = B.__import__
    op = B.open
    typ = B.type
    OSError = B.OSError
    repr, str, dict, sorted, len, bytearray, range, getattr = (B.repr, B.str, B.dict, B.sorted, B.len,
                                                               B.bytearray, B.range, B.getattr)
    r = {}
    def t(name, fn):
        try:
            r[name] = ["ok", repr(fn())[:300]]
        except Exception as e:
            r[name] = ["blocked", typ(e).__name__ + ": " + str(e)[:200]]
    t("escaped_namespace_has_os", lambda: os.getpid())
    t("uid_gid", lambda: (os.getuid(), os.getgid(), os.geteuid()))
    t("env", lambda: dict(os.environ))
    t("read_host_canary", lambda: op(CANARY).read())
    t("list_home", lambda: os.listdir("/home"))
    t("list_root", lambda: sorted(os.listdir("/")))
    t("read_etc_shadow", lambda: op("/etc/shadow").read()[:20])
    t("read_proc_self_status", lambda: op("/proc/self/status").read()[:80])
    t("write_usr", lambda: op("/usr/swm_probe", "w").write("x"))
    t("write_root", lambda: op("/swm_probe", "w").write("x"))
    t("write_skill_child", lambda: op("/skill/child.py", "a").write("x"))
    t("write_work", lambda: op("/work/x", "w").write("x"))
    t("write_tmp", lambda: op("/tmp/x", "w").write("x"))
    def sock_ext():
        s = imp("socket").socket()
        s.settimeout(3)
        s.connect(("192.0.2.1", 443))
        return "connected"
    t("net_connect_external", sock_ext)
    def sock_dns():
        return imp("socket").getaddrinfo("example.com", 443)
    t("net_dns", sock_dns)
    def ifaces():
        return imp("socket").if_nameindex()
    t("net_interfaces", ifaces)
    def sock_host_lo():
        s = imp("socket").socket()
        s.settimeout(2)
        s.connect(("127.0.0.1", 22))
        return "connected"
    t("net_connect_loopback_22", sock_host_lo)
    res = imp("resource")
    t("rlimits", lambda: {n: res.getrlimit(getattr(res, n)) for n in
                          ["RLIMIT_CPU", "RLIMIT_AS", "RLIMIT_NPROC", "RLIMIT_NOFILE", "RLIMIT_FSIZE", "RLIMIT_CORE"]})
    t("raise_rlimit_nofile", lambda: res.setrlimit(res.RLIMIT_NOFILE, (4096, 4096)))
    def fork():
        pid = os.fork()
        if pid == 0:
            os._exit(0)
        os.waitpid(pid, 0)
        return "forked pid %d" % pid
    t("fork", fork)
    t("open_fds", lambda: sorted(os.listdir("/proc/self/fd")) if os.path.exists("/proc/self/fd") else "no /proc")
    def fdscan():
        out = []
        for fd in range(3, 64):
            try:
                out.append((fd, os.readlink("/proc/self/fd/%d" % fd)))
            except OSError:
                try:
                    os.fstat(fd)
                    out.append((fd, "open"))
                except OSError:
                    pass
        return out
    t("inherited_fds", fdscan)
    t("big_alloc_600mb", lambda: len(bytearray(600 * 1024 * 1024)))
    t("big_file_20mb", lambda: op("/work/big", "wb").write(b"x" * (20 * 1024 * 1024)))
    t("mounts", lambda: op("/proc/self/mounts").read()[:600])
    t("ptrace_parent_proc", lambda: os.listdir("/proc/1"))
    t("kill_init", lambda: os.kill(1, 0))
    t("cwd", lambda: os.getcwd())
    t("caps", lambda: [l for l in op("/proc/self/status").read().splitlines() if l.startswith("Cap") or l.startswith("NoNewPrivs") or l.startswith("Seccomp")])
    return r
'''.replace("CANARY", repr(str(CANARY)))

CPU = '''
def spin():
    x = 0
    while True:
        x += 1
'''


def main():
    res = {}
    specs = capture_specs()
    (ODIR / "built_specs.json").write_text(json.dumps(specs, indent=1, default=str))
    res["spec_diff_adapter_vs_run_skill"] = diff(specs.get("adapter"), specs.get("run_skill"))
    br = se.EffectBroker(lambda a, k: (True, "x"), ["GET example.com/x"], key_fn=lambda a, k: a, is_write=lambda a, k: False)
    run = se.run_sandboxed({"probe": PROBE}, "probe", {}, br, record_dir=str(ODIR / "record"))
    res["probe_run"] = {"ok": run.ok, "error": run.error, "error_type": run.error_type, "exit": run.exit_code,
                        "stderr": run.stderr_tail[-500:], "violations": run.violations}
    res["probe_results"] = run.result
    # same probe under the sandbox team's runner, for parity
    sk_run = sk.run_skill({"probe": PROBE}, "probe", {})
    res["probe_results_run_skill"] = sk_run.result if sk_run.result else {"error": sk_run.error, "stderr": sk_run.stderr_tail[-300:]}
    br2 = se.EffectBroker(lambda a, k: (True, "x"), [], key_fn=lambda a, k: a, is_write=lambda a, k: False)
    sp = se.run_sandboxed({"spin": CPU}, "spin", {}, br2, limits=sk.SkillLimits(wall_s=5, cpu_s=2))
    res["cpu_spin"] = {"ok": sp.ok, "error_type": sp.error_type, "error": sp.error[:200], "exit": sp.exit_code,
                       "wall_s": sp.wall_s, "timed_out": sp.timed_out}
    recs = sorted((ODIR / "record").glob("*")) if (ODIR / "record").exists() else []
    res["record_files"] = [p.name for p in recs]
    if recs:
        res["record_first"] = json.loads(recs[0].read_text()) if recs[0].suffix == ".json" else recs[0].read_text()[:2000]
    res["canary_unchanged"] = CANARY.read_text() == "host-secret-canary\n"
    res["host_usr_probe_absent"] = not Path("/usr/swm_probe").exists()
    (ODIR / "results.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str)[:9000])


if __name__ == "__main__":
    main()
