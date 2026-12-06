"""crucible6.iso.fs: what each role can read (client tree, site-packages view, exposure guard) and per-instance uids."""
import os
import shutil
import tempfile

import pytest

from crucible6.iso import bundle, fs

needs_root = pytest.mark.skipif(os.geteuid() != 0, reason="the jail trees are root-owned")


@needs_root
def test_the_client_tree_holds_exactly_the_client_files_and_is_verified_on_reuse():
    d = fs.client_tree()
    want = {}
    for rel in fs.CLIENT_FILES:
        with open(os.path.join(fs.src_root(), rel), "rb") as fh:
            want[rel] = fh.read()
    assert fs.tree_matches(d, want)
    assert sorted(os.listdir(os.path.join(d, "crucible6_client"))) == sorted(os.path.basename(f)
                                                                             for f in fs.CLIENT_FILES)
    st = os.stat(d)
    assert st.st_uid == 0 and not st.st_mode & 0o022
    victim = os.path.join(d, "crucible6_client", "env.py")       # a tampered tree is detected and refused
    os.chmod(victim, 0o666)
    try:
        assert not fs.tree_matches(d, want)
        with pytest.raises(fs.IsolationError):
            fs.client_tree()
    finally:
        os.chmod(victim, 0o644)
    assert fs.client_tree() == d


@needs_root
def test_the_learner_site_view_is_an_allow_list_without_crucible_or_path_files():
    view, ro = fs.site_view(fs.LEARNER_MODULES)
    names = set(os.listdir(view))
    assert {"numpy", "jax", "jaxlib", "flax", "optax"} <= names
    assert not any("crucible" in n.lower() or n.endswith((".pth", ".egg-link")) for n in names), names
    site = os.path.realpath(fs.site_packages())
    assert site not in ro and all(os.path.dirname(p) == site for p in ro)
    full = set(os.listdir(site))
    assert len(names) < len(full) / 2, (len(names), len(full))      # an allow-list, not "everything but crucible"
    assert "torch" not in names


def test_the_exposure_guard_refuses_protected_paths():
    sealed, roots = fs.protected("learner", ["/var/tmp/orchestrator-x"])
    pkg = os.path.join(os.path.realpath(fs.src_root()), "crucible6")
    assert pkg in sealed and fs.repo_root() in roots
    assert fs.exposure([pkg], sealed, roots)
    assert fs.exposure([os.path.join(pkg, "gen")], sealed, roots)
    assert fs.exposure([os.path.dirname(fs.repo_root())], sealed, roots)
    assert fs.exposure(["/usr"], sealed, roots) is None
    assert fs.exposure(["/var/tmp/orchestrator-x/cfg"], sealed, roots)
    assert fs.exposure(["/var/tmp"], sealed, roots)
    s2, r2 = fs.protected("simulator", ["/var/tmp/evaluator-y"])
    assert fs.exposure([fs.src_root()], s2, r2) is None and fs.exposure(["/var/tmp/evaluator-y"], s2, r2)


@needs_root
def test_role_uids_are_claimed_per_instance_and_released():
    a, b = fs.claim_uid("learner"), fs.claim_uid("learner")
    try:
        assert a != b and fs.UID_BASE <= a < fs.UID_BASE + fs.UID_SPAN and {a, b} <= set(fs.my_claims())
    finally:
        fs.release_uid(a)
        fs.release_uid(b)
    assert not ({a, b} & set(fs.my_claims()))


@needs_root
def test_the_track_a_bundle_copies_the_learner_modules_verbatim_and_nothing_else_of_crucible6():
    files = bundle.bundle_files()
    pkg = os.path.join(fs.src_root(), "crucible6")
    rels = bundle.learn_files()
    for rel in rels:
        with open(os.path.join(pkg, rel), "rb") as fh:
            assert files["c6learner/" + rel] == fh.read(), rel
    assert set(files) == {"c6learner/" + r for r in rels} | {
        "c6learner/__init__.py", "c6learner/config.py", "c6learner/schema.py", "c6learner/drive.py"}
    d = bundle.track_a_bundle()
    assert fs.tree_matches(d, files)


@needs_root
def test_reachable_copy_of_a_private_directory():
    d = tempfile.mkdtemp()                     # 0700 under a root-only temp root: not traversable for a role uid
    try:
        with open(os.path.join(d, "m.py"), "w") as fh:
            fh.write("X = 1\n")
        os.chmod(d, 0o700)
        c = fs.reachable_copy(d)
        assert c != d and open(os.path.join(c, "m.py")).read() == "X = 1\n"
        os.chmod(d, 0o755)
        if fs._traversable(d):
            assert fs.reachable_copy(d) == d
    finally:
        shutil.rmtree(d, ignore_errors=True)
