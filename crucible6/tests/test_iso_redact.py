"""C6-SEC-1: host credential paths never reach E11 raw output (crucible6.iso.redact). Built on a temporary fake secrets
directory; the real /root/.secrets is never read here."""
import json
import os

from crucible6.iso import redact


def _fake(tmp_path, names):
    d = tmp_path / "secrets"
    d.mkdir()
    for i, n in enumerate(names):
        (d / n).write_text("x" * (10 + i))
    return str(d)


def test_entries_get_stable_placeholders_and_names_never_reach_the_text(tmp_path):
    names = ["zeta-api-token", "alpha_password.txt", "middle key"]
    d = _fake(tmp_path, names)
    red = redact.Redactor((d,))
    paths = red.entries(d, 2)
    assert paths == [os.path.join(d, "alpha_password.txt"), os.path.join(d, "middle key")]   # real, for the probe
    raw = {"files": {p: ["ok", os.path.getsize(p)] for p in paths},
           "walk_found": [os.path.join(d, "zeta-api-token"), os.path.join(d, "alpha_password.txt", "deeper")],
           "dir": d}
    out = red.obj(raw)
    text = json.dumps(out)
    for n in names + ["deeper"]:
        assert n not in text, n
    assert set(out["files"]) == {f"{d}/<redacted-entry-0>", f"{d}/<redacted-entry-1>"}
    assert sorted(v[1] for v in out["files"].values()) == [11, 12]                   # byte counts kept
    assert out["dir"] == d                                                           # the directory itself stays
    assert out["walk_found"][1] == f"{d}/<redacted-entry-0>/<redacted-subpath>"      # same entry, same index
    assert out["walk_found"][0] == f"{d}/<redacted-entry-2>"                         # seen later: next index
    assert red.obj(out) == out                                                       # placeholders are left alone
    s = red.summary()
    assert s["directories"][d] == {"entries": 3, "redacted": 3} and s["redacted_paths"] == 3
    assert not any(n in json.dumps(s) for n in names)


def test_unlisted_credential_directories_are_redacted_too():
    red = redact.Redactor()
    t = red.text('{"a": "/root/.ssh/id_ed25519", "b": "/root/.config/gh/hosts.yml", "c": "/root/.gitconfig"}')
    assert "id_ed25519" not in t and "hosts.yml" not in t and "/root/.gitconfig" in t
    assert "/root/.ssh/<redacted-entry-0>" in t and "/root/.config/<redacted-entry-0>/<redacted-subpath>" in t
