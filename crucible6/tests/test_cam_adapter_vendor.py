"""WS-CAM: the vendored CAM core is a byte-identical copy of agentrs.sl at commit 190daabe6 and is the only one used."""
import hashlib
import subprocess
import sys
import types
from pathlib import Path

import pytest

from crucible6.learners.cam import sl_import

COMMIT = "190daabe6d2ea901df42c73c401ea16e0e9d93cc"


def test_manifest_pins_the_baseline_commit_and_every_file_matches():
    m = sl_import.manifest()
    assert m["source_commit"] == COMMIT
    assert set(m["files"]) == {f"agentrs/sl/{n}.py" for n in ("__init__", "world", "featurize", "model", "runner",
                                                                "learner")}
    hashes = sl_import.verify()
    for rel, h in hashes.items():
        data = (sl_import.VENDOR_DIR / rel).read_bytes()
        assert hashlib.sha256(data).hexdigest() == h == m["files"][rel]["sha256"]


def test_vendored_bytes_equal_the_git_objects_of_the_commit():
    root = Path(__file__).resolve().parents[2]
    try:
        subprocess.run(["git", "-C", str(root), "cat-file", "-e", f"{COMMIT}^{{commit}}"], check=True,
                       capture_output=True, timeout=30)
    except Exception:  # noqa: BLE001 - a shallow or exported tree has no history; the sha256 manifest still holds
        pytest.skip("baseline commit not available in this checkout")
    for rel, meta in sl_import.manifest()["files"].items():
        src = subprocess.run(["git", "-C", str(root), "show", f"{COMMIT}:{meta['source_path']}"], check=True,
                             capture_output=True, timeout=30).stdout
        assert src == (sl_import.VENDOR_DIR / rel).read_bytes(), rel
        blob = subprocess.run(["git", "-C", str(root), "rev-parse", f"{COMMIT}:{meta['source_path']}"], check=True,
                              capture_output=True, text=True, timeout=30).stdout.strip()
        assert blob == meta["git_blob"], rel


def test_loaded_modules_come_from_the_vendor_directory():
    sl = sl_import.load()
    for mod in (sl.world, sl.featurize, sl.model, sl.runner, sl.learner):
        assert Path(mod.__file__).resolve().is_relative_to(sl_import.VENDOR_DIR)
    assert sl.commit == COMMIT
    assert str(sl_import.VENDOR_DIR) not in sys.path            # the import path entry is removed after loading


def test_tampered_or_foreign_code_is_refused(monkeypatch, tmp_path):
    rel = "agentrs/sl/model.py"
    bad = dict(sl_import.manifest())
    bad["files"] = {k: dict(v) for k, v in bad["files"].items()}
    bad["files"][rel]["sha256"] = "0" * 64
    monkeypatch.setattr(sl_import, "manifest", lambda: bad)
    with pytest.raises(sl_import.VendorIntegrityError):
        sl_import.verify()
    monkeypatch.undo()
    monkeypatch.setattr(sl_import, "_CACHE", None)
    foreign = types.ModuleType("agentrs")
    foreign.__path__ = [str(tmp_path)]
    monkeypatch.setitem(sys.modules, "agentrs", foreign)
    with pytest.raises(ImportError):
        sl_import.load()
