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
    idx = cn.digest_index(str(run), 1000)                     # room for the newest note in full only
    lines = idx.splitlines()
    assert "3 notes CAM wrote in earlier runs" in lines[0] and "the newest 1 in full" in lines[0]
    assert "[note 3, written 2026-11-29T22:31:35Z, in full]" in idx and ("note 2: hypothesis" + "x" * 0) in idx
    assert "[note 2] 2026-11-29T22:30:35Z: note 1:" in idx         # older ones as their beginnings, newest kept
    assert idx.index("[note 2]") < idx.index("[note 3, written")
    short = cn.digest_index(str(run), 700)                    # tight budget: the newest note is kept
    assert "note 2:" in short and "note 0:" not in short


def test_nothing_without_carried_notes(tmp_path):
    assert cn.digest_index(str(tmp_path), 4000) == "" and cn.adopt_into_notebook(str(tmp_path / "nb"), str(tmp_path)) == 0


def test_notes_are_read_a_page_at_a_time_with_the_paging_first(tmp_path):
    from types import SimpleNamespace as NS
    from cam_live.harness.internal import InternalExecutor
    run = tmp_path / "run"
    (run / "exec").mkdir(parents=True)
    cn.write_carried(str(run), _notes(7))
    ex = InternalExecutor(str(run / "exec"))                   # adopts the carried notes into its notebook
    text = ex._inspect(NS(arguments={"what": "notes", "offset": 2, "limit": 2}, action_id="a",
                          operation="internal.inspect")).text
    obs = ex._inspect(NS(arguments={"what": "notes", "offset": 2, "limit": 2}, action_id="a2",
                         operation="internal.inspect"))
    assert obs.kind == "document"                              # shown in full by the proposer, not cut at 600
    assert text.startswith("CAM's notebook - notes 3-4 of 7 (oldest first); next offset: 4")
    assert "[note 3] written 2026-11-29T22:31:35Z, earlier run discord-100-planning" in text and "note 2:" in text
    # without offset: the next unread notes (a readable page), page after page, then the newest
    pages = [ex._inspect(NS(arguments={"what": "notes"}, action_id=f"b{i}", operation="internal.inspect")).text
             for i in range(4)]
    assert "note 4:" in pages[0] and "note 2:" not in pages[0] and all(len(p) < 4200 for p in pages)
    assert any("note 6:" in p for p in pages[:3]) and "next offset: None" in pages[-1]
    st = ex.snapshot_state()
    ex2 = InternalExecutor(str(run / "exec"))
    ex2.restore_state(st)
    assert ex2._notes_cursor == ex._notes_cursor == 7


def test_the_whole_notebook_is_shown_when_it_fits(tmp_path):
    """Live run 6: 20 short notes as an index of beginnings sent CAM back to read them page by page (30 of 60
    decisions). When every note fits the budget, all are shown in full and nothing is left to read."""
    run = tmp_path / "run"
    run.mkdir()
    cn.write_carried(str(run), _notes(3))
    idx = cn.digest_index(str(run), 4000)
    assert "every one of them in full" in idx.splitlines()[0]
    for i in range(3):
        assert f"[note {i + 1}, written" in idx and f"note {i}: hypothesis and lesson " + "x" * 300 in idx
    assert "offset=" not in idx
    big = cn.digest_index(str(run), 1000)                        # does not fit: the index as before
    assert "every one of them" not in big and "the newest 1 in full" in big

