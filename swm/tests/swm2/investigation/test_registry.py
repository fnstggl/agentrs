"""The bill counts every run once: repeated, failed, stopped and cut-off jobs (R000011/F34, R000014/F43)."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), *[".."] * 3, "experiments", "swm3", "handoff"))
import registry as R  # noqa: E402


def test_repeated_and_unfinished_runs_are_on_the_bill(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "RUNS", str(tmp_path))
    json.dump({"job": "a.1", "seconds": 40.0}, open(tmp_path / "done_a.1.json", "w"))        # third run: it overwrote the record of the first two
    (tmp_path / "log_crew1.txt").write_text("--- 10:00:00 a.1\nfinished a.1 100 s\n--- 10:02:00 b.1\nstep 7 s\n--- 10:12:00 a.1\nfinished a.1 30 s\n")
    (tmp_path / "log_crew2.txt").write_text("--- 10:00:00 a.1\nfinished a.1 40 s\nFAILED c.1 by hand\n--- 10:20:00 d.1\nstep 5 s\n")
    os.utime(tmp_path / "log_crew2.txt", (86400 + 37800, 86400 + 37800))                     # last sign of life 10:30
    assert R.repeated() == {"a.1": 130.0}                                                    # and not counted twice when read again
    assert R.repeated() == {"a.1": 130.0} and sum(f["s"] for f in R.finished()) + 130 == 170
    s = {x["job"]: x for x in R.stopped()}
    assert s["b.1"]["s"] == 600 and s["d.1"]["s"] == 600 and s["d.1"]["open"] and "a.1" not in s
    assert [x["job"] for x in R.failed()] == ["c.1"]
