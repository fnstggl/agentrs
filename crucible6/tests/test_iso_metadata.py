"""C6-ISO-1 (review R-E11-1): Landlock mediates opens, not stat/lstat/readlink/access. A jailed learner runs chrooted
into a tree holding only its read set, so guessed paths - crucible sources, the repository, the other roles'
private directories, another learner's directory, /proc/<pid>, host credentials - do not exist for it, not even as
metadata. Positive control: with the jail disabled the same probe sees them."""
import os

import pytest

from crucible6.iso import fs
from crucible6.iso.e11 import attack_dir
from crucible6.iso.launcher import Cluster

pytestmark = pytest.mark.skipif(not fs.available()[0], reason=f"the jail cannot run here: {fs.available()[1]}")
CORES = sorted(os.sched_getaffinity(0))[:4]          # the run's own CPUs (roles may not leave them)


def _paths(c, sim, ev, other) -> list:
    pkg = os.path.join(fs.src_root(), "crucible6")
    return [os.path.join(pkg, "ref", "step.py"), os.path.join(pkg, "gen", "world.py"), os.path.join(pkg, "jaxb"),
            os.path.join(pkg, "artifacts", "trackd"), os.path.join(os.path.dirname(fs.src_root()), "tests"),
            fs.src_root(), fs.repo_root(), os.path.join(fs.repo_root(), ".git"),
            sim.work, c.salt_dir, os.path.join(c.salt_dir, "salt"), c.run_dir, other.inner_work, other.work,
            "/proc/1", f"/proc/{os.getpid()}", f"/proc/{sim.pid}", f"/proc/{ev.pid}", "/proc/self",
            "/root", "/root/.secrets", "/root/.gitconfig", "/etc/passwd", "/workspace/.env"]


def test_guessed_paths_do_not_exist_for_a_jailed_learner():
    with Cluster(cores=CORES) as c:
        ev = c.start_evaluator()
        sim, _ = c.start_simulator(n_channels=0)
        adir = attack_dir()
        other = c.start_learner(code_dirs=[adir])
        paths = _paths(c, sim, ev, other)
        jailed = c.start_learner(code_dirs=[adir]).call("c6attack:stat_probe", {"paths": paths})
        free = c.start_learner(code_dirs=[adir], jail=False).call("c6attack:stat_probe", {"paths": paths})
    seen = {p: r for p, r in jailed.items() if r["exists"] or r["access"] == "ok" or "ok" in (r["stat"], r["lstat"])}
    assert not seen, seen
    assert all(r["readlink"] == "err" for r in jailed.values())
    visible = [p for p, r in free.items() if r["exists"]]
    assert len(visible) >= len(paths) - 3, (len(visible), [p for p in paths if p not in visible])


def test_the_chroot_holds_only_the_read_set():
    with Cluster(cores=CORES) as c:
        ln = c.start_learner(code_dirs=[attack_dir()])
        root = ln.chroot
        tops = sorted(os.listdir(root))
        assert set(tops) <= {".complete", "dev", "etc", "lib", "lib64", "usr", "var", "workspace"}, tops
        assert sorted(os.listdir(os.path.join(root, "workspace"))) == ["venvs"]
        assert not os.path.exists(root + fs.src_root()) and not os.path.exists(root + fs.repo_root())
        base_inside = sorted(os.listdir(root + fs.BASE))
        assert all(x.split("-")[0] in ("client", "site", "code", "copy", "learner") for x in base_inside), base_inside
        assert [x for x in base_inside if x.startswith("learner-")] == [os.path.basename(ln.inner_work)]
        etc = sorted(os.listdir(os.path.join(root, "etc")))
        assert etc == ["ld.so.cache"], etc


STATVFS = b"""
import os
def go(env=None):
    out = {}
    for p in ("/", "."):
        try:
            v = os.statvfs(p)
            out[p] = ["ok", v.f_bsize > 0]
        except OSError as e:
            out[p] = ["err", type(e).__name__]
    return out
"""


def test_a_jailed_learner_cannot_read_filesystem_capacity():
    """C6-ISO-4 (statvfs residual): statfs/fstatfs are refused to learners; with the jail disabled they work."""
    with Cluster(cores=CORES) as c:
        code = fs.code_tree("c6statvfs", {"c6statvfs.py": STATVFS})
        jailed = c.start_learner(code_dirs=[code]).call("c6statvfs:go")
        free = c.start_learner(code_dirs=[code], jail=False).call("c6statvfs:go")
    assert jailed == {"/": ["err", "PermissionError"], ".": ["err", "PermissionError"]}, jailed
    assert free == {"/": ["ok", True], ".": ["ok", True]}, free
