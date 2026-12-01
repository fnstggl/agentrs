"""Reading memory (2026-12-01, live run 6): what CAM read stays in its prompt."""
def test_reading_memory_keeps_the_newest_distinct_reads_in_full(tmp_path):
    import tempfile
    from cam_live.agent import CamLiveAgent
    from cam_live.contracts import Observation
    from cam_live.contracts import SimClock
    from int_helpers import agent_config
    pages = [Observation(obs_id=f"obs_doc_{i}", ts=float(i), kind="document",
                         text=f"CAM's notebook - notes {i}: " + chr(97 + i) * 2000, data={}) for i in range(4)]
    again = Observation(obs_id="obs_doc_9", ts=9.0, kind="document", text=pages[3].text, data={})
    a = CamLiveAgent(agent_config(seed=0, id_salt="rdm", proposer_read_text_chars=4000, proposer_read_docs=3,
                                  proposer_read_total_chars=10000), tempfile.mkdtemp(dir=str(tmp_path)),
                     clock=SimClock())
    for o in pages + [again]:
        a._note_obs(o)
    d = a._digest()
    full = [ln for ln in d.splitlines() if ln.startswith("[document] CAM's notebook") and len(ln) > 1000]
    # the three newest distinct reads, oldest first, each complete; the repeated read is shown once
    assert [ln[:35] for ln in full] == [f"[document] CAM's notebook - notes {i}" for i in (1, 2, 3)]
    assert all(ln.endswith(chr(97 + i) * 2000) for ln, i in zip(full, (1, 2, 3)))
    assert d.count("notes 3:") == 1 and "notes 0: " + "a" * 600 not in d      # the oldest only as its beginning
