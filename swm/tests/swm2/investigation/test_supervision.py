import json
import subprocess

import pytest

from swm2.investigation import supervision as V


@pytest.fixture
def repo(tmp_path):
    """A supervisor branch in a local fixture with two reviews."""
    r = tmp_path / "r"
    g = lambda *a: subprocess.run(["git", "-C", str(r), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *a], check=True, capture_output=True, text=True).stdout
    (r / "supervision" / "REVIEWS").mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(r)], check=True)

    def add(i, items):
        (r / "supervision" / "REVIEWS" / f"R{i:06d}.json").write_text(json.dumps({"id": f"R{i:06d}", "verdict": "v", "findings": [{"item": k, "severity": "BLOCKS_X"} for k in items]}))
        g("add", "-A"), g("commit", "-q", "-m", str(i)), g("update-ref", V.REF, "HEAD")
    add(1, ["F1", "F2"])
    st = tmp_path / "s.json"
    return r, st, add


def test_unread_review_stops_a_long_run(repo):
    r, st, add = repo
    (r / "e.txt").write_text("one")
    sha = V.git("hash-object", str(r / "e.txt"), root=str(r)).strip()
    ack = [{"review_id": "R000001", "item": i, "state": "ADDRESSED", "reason": "", "evidence_path": "e.txt", "evidence_sha": sha[:12]} for i in ("F1", "F2")]
    st.write_text(json.dumps({"last_review_id": "R000001", "acknowledged": ack}))
    c = V.gate(root=str(r), status=str(st))
    assert not c["online"] and not c["blockers"] and not c["stale"]                            # the fixture has no remote: visibly offline, never "fresh"
    add(2, ["F3"])
    c = V.check(root=str(r), status=str(st))
    assert c["unseen"] == ["R000002"] and c["unanswered"] == ["R000002/F3"]
    with pytest.raises(SystemExit):
        V.gate(root=str(r), status=str(st))
    ack.append({"review_id": "R000002", "item": "F3", "state": "OPEN", "reason": "later"})
    st.write_text(json.dumps({"last_review_id": "R000002", "acknowledged": ack}))
    assert V.gate(root=str(r), status=str(st))["blockers"] == ["R000002/F3: BLOCKS_X"]         # answered but open: work goes on, the claim does not
    (r / "e.txt").write_text("two")
    assert V.check(root=str(r), status=str(st))["stale"] == ["R000001/F1", "R000001/F2"]       # evidence changed after it was cited


def test_format_is_the_agreed_one(monkeypatch, tmp_path):
    monkeypatch.setattr(V, "STATUS", str(tmp_path / "s.json"))
    with pytest.raises(ValueError):
        V.update(something_else=1)
    with pytest.raises(ValueError):
        V.answer("R000001", "F1", "APPROVED", "")
    assert set(V.update(phase="x")) == set(V.FIELDS)
