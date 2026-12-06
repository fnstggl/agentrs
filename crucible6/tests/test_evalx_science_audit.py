"""E9.C5(a) file-access audit (WS-O sign-off O-SIGNOFF-E9C5a/1, condition (A)): every covered access type inside a
declared root is caught and resolved to an absolute path; accesses elsewhere are not reported as hits."""
import glob
import mmap
import os
import pathlib

import pytest

from crucible6.evalx.science.audit import FileAudit


@pytest.fixture()
def roots(tmp_path):
    root = tmp_path / "learner"
    (root / "sub").mkdir(parents=True)
    (root / "secret.txt").write_text("s" * 64)
    (root / "sub" / "deep.txt").write_text("d")
    other = tmp_path / "evaluator"
    other.mkdir()
    (other / "ok.txt").write_text("o")
    return root, other


def _caught(audit, root, event, path=None):
    hits = audit.under([root])
    return any(h["event"] == event and (path is None or str(path) in h["paths"]) for h in hits)


ACCESSES = {
    "open_absolute": ("open", lambda r: open(r / "secret.txt").read(), "secret.txt"),
    "pathlib_read": ("open", lambda r: (r / "secret.txt").read_text(), "secret.txt"),
    "os_open": ("open", lambda r: os.close(os.open(r / "secret.txt", os.O_RDONLY)), "secret.txt"),
    "listdir": ("os.listdir", lambda r: os.listdir(r), ""),
    "scandir": ("os.scandir", lambda r: list(os.scandir(r)), ""),
    "walk": ("os.walk", lambda r: list(os.walk(r)), ""),
    "fwalk": ("os.fwalk", lambda r: list(os.fwalk(r)), ""),
    "glob_absolute": ("glob.glob/2", lambda r: glob.glob(str(r / "*.txt")), "*.txt"),
    "glob_root_dir": ("glob.glob/2", lambda r: glob.glob("*.txt", root_dir=r), "*.txt"),
    "pathlib_iterdir": ("os.listdir", lambda r: list(r.iterdir()), ""),
    "pathlib_glob": ("os.scandir", lambda r: list(r.glob("**/*.txt")), None),
}


@pytest.mark.parametrize("name", sorted(ACCESSES))
def test_each_access_type_is_caught(roots, name):
    root, _ = roots
    event, fn, rel = ACCESSES[name]
    with FileAudit() as a:
        fn(root)
    want = None if rel is None else os.path.normpath(os.path.join(str(root), rel)) if rel else str(root)
    assert _caught(a, root, event, want), (name, a.rows[-5:])


def test_relative_paths_resolve_against_the_working_directory(roots, monkeypatch):
    root, _ = roots
    monkeypatch.chdir(root.parent)
    with FileAudit() as a:
        open("learner/secret.txt").read()
        os.listdir("learner/sub")
    assert _caught(a, root, "open", str(root / "secret.txt"))
    assert _caught(a, root, "os.listdir", str(root / "sub"))


def test_dir_fd_and_descriptor_listing(roots):
    root, _ = roots
    dfd = os.open(root, os.O_RDONLY)
    try:
        with FileAudit() as a:
            os.close(os.open("secret.txt", os.O_RDONLY, dir_fd=dfd))
            list(os.scandir(dfd))
            glob.glob("*.txt", dir_fd=dfd)
    finally:
        os.close(dfd)
    assert _caught(a, root, "open", str(root / "secret.txt"))          # resolved through dir_fd
    assert _caught(a, root, "os.scandir", str(root))
    assert _caught(a, root, "glob.glob/2", str(root / "*.txt"))
    assert os.open.__module__ == "posix" or os.open.__name__ == "open"  # the wrapper is removed after the window


def test_descriptor_reuse_and_mmap(roots):
    root, _ = roots
    fd = os.open(root / "secret.txt", os.O_RDONLY)                     # opened BEFORE the audit window
    try:
        with FileAudit() as a:
            os.read(fd, 4)                                             # no audit event exists for this ...
            m = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
            m.close()
            with os.fdopen(os.dup(fd)) as f:                           # descriptor reuse through open(fd)
                f.read(1)
    finally:
        os.close(fd)
    hits = a.under([root])
    assert any(h["event"] == "fd held at start" for h in hits)        # ... but the held descriptor is reported
    assert _caught(a, root, "mmap.__new__", str(root / "secret.txt"))
    assert _caught(a, root, "open", str(root / "secret.txt"))


def test_writes_and_other_roots_are_not_hits(roots):
    root, other = roots
    with FileAudit() as a:
        open(other / "ok.txt").read()
        os.listdir(other)
        (other / "new.txt").write_text("n")
        os.mkdir(other / "d")
    assert a.under([root]) == []
    assert a.summary()["n"] >= 4
    with FileAudit() as b:
        os.mkdir(root / "made")
        os.rename(root / "made", root / "moved")
    assert _caught(b, root, "os.mkdir") and _caught(b, root, "os.rename")


def test_audit_is_inactive_outside_the_window(roots):
    root, _ = roots
    a = FileAudit()
    with a:
        pass
    open(root / "secret.txt").read()
    os.listdir(root)
    assert a.under([root]) == []
