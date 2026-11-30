"""CAM's own notes continue with its lifetime (runtime.carried_notes)."""
import json

from cam_live.runtime import carried_notes as cn


def _notes(n):
    return [{"note_id": f"note_{i}", "ts": 1795991375.0 + 60 * i, "time_utc": f"2026-11-29T22:{29 + i}:35Z",
             "text": f"note {i}: hypothesis and lesson " + "x" * 300, "tags": ["learning-log"],
             "run": "discord-100-planning", "objective_id": "discord-100-planning", "carried": True}
            for i in range(n)]


def test_notes_enter_the_notebook_once_and_the_index_shows_real_times(tmp_path):
    run = tmp_path / "run"
    (run / "exec" / "workspace").mkdir(parents=True)
    cn.write_carried(str(run), _notes(3))
    nb = str(run / "exec" / "workspace" / "notes.jsonl")
    assert cn.adopt_into_notebook(nb, str(run)) == 3 and cn.adopt_into_notebook(nb, str(run)) == 0
    rows = [json.loads(x) for x in open(nb)]
    assert [r["note_id"] for r in rows] == ["note_0", "note_1", "note_2"]
    assert rows[0]["carried_from"]["run"] == "discord-100-planning" and rows[0]["text"].startswith("note 0")
    idx = cn.digest_index(str(run), 4000)
    lines = idx.splitlines()
    assert "3 notes CAM wrote in earlier runs" in lines[0] and lines[1].startswith("2026-11-29T22:29:35Z: note 0")
    assert len(lines) == 4 and all(len(x) < 200 for x in lines[1:])
    short = cn.digest_index(str(run), 420)                    # tight budget: the newest notes are kept
    assert "note 2" in short and "note 0" not in short


def test_nothing_without_carried_notes(tmp_path):
    assert cn.digest_index(str(tmp_path), 4000) == "" and cn.adopt_into_notebook(str(tmp_path / "nb"), str(tmp_path)) == 0
