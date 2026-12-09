"""WS-REV3: cam60 run census (start time, source commit, dirty flag, hash chain), accounting identities, compute,
frozen-evaluation flags, and the adapter 6.0 drop accounting from the checkpoints' own counters (read from
ckpt_counters.json, written by ckpt_counters.py). Also cam (adapter 5.0) update counts for comparison.
Usage: python -I c60_census_accounting.py <ckpt_counters.json> <results/summary.json>"""
import hashlib, json, sys
from pathlib import Path

RUNS = Path("/workspace/crucible6-runs/exp/phase2/runs")
CK = json.load(open(sys.argv[1]))
S = json.load(open(sys.argv[2]))
AMEND_C_COMMIT, AMEND_C_UTC = "2c08cfec3d4cbfdc999bcc49c68dac7a884cf5d7", "2026-12-09T01:56:15Z"


def load(run):
    raw = (RUNS / run / "run_record.jsonl").read_bytes()
    lines = raw.splitlines()
    recs = [json.loads(x) for x in lines]
    ok = recs[0]["prev_sha256"] == "0" * 64 and all(r["seq"] == i for i, r in enumerate(recs)) and all(
        recs[i]["prev_sha256"] == hashlib.sha256(lines[i - 1]).hexdigest() for i in range(1, len(recs)))
    return recs, ok, hashlib.sha256(raw).hexdigest()


tot = dict(cpu_s=0.0, wall_s=0.0, tf=0.0, inf=0.0, trans=0, grad=0)
for s in (0, 1, 2):
    run = f"cam60-s{s}"
    recs, ok, sha = load(run)
    st, end = recs[0], recs[-1]
    evs = [r for r in recs if r["record_type"] == "evaluation"]
    ex = end["experience"]["run"]
    c = end["compute"]
    ann = json.loads((RUNS / run / "annotations.json").read_text())
    print(f"== {run}: chain {'OK' if ok else 'BROKEN'}; file sha256 {sha[:16]} (summary.json: "
          f"{S['runs'][run]['run_record_sha256'][:16]}, equal {sha == S['runs'][run]['run_record_sha256']})")
    print(f"   run_start {st['time_utc']} (after amendment C {AMEND_C_UTC}: {st['time_utc'] > AMEND_C_UTC}); "
          f"source {st['source_commit'][:9]} (== amendment C commit: {st['source_commit'] == AMEND_C_COMMIT}); "
          f"worktree_dirty {st['worktree_dirty']}; group {st['run_group']}; condition {st['condition']}")
    lv = st["learner_version"]
    print(f"   adapter {lv['adapter_version']} '{lv['adapter_label']}' impl {lv['implementation']} threads "
          f"{lv['threads']}; annotations.json agrees: {ann['cam_adapter'] == lv}; env {st['run_config']['extra']['env']}")
    print(f"   run_end {end['time_utc']} status {end['status']} reason {end['termination_reason']} "
          f"unreached {end['unreached_targets']} censored {end['censored_targets']}")
    ident = ex["agent_environment_transitions"] + ex["inactive_slot_steps"] == 2 * ex["environment_ticks"]
    ev_sum = sum(e["evaluation_transitions"] for e in evs)
    print(f"   active {ex['agent_environment_transitions']} + inactive {ex['inactive_slot_steps']} = "
          f"{ex['agent_environment_transitions'] + ex['inactive_slot_steps']} vs 2 x ticks {2 * ex['environment_ticks']}: "
          f"{ident}; evaluation transitions {ex['evaluation_transitions']} == sum over {len(evs)} evaluation records "
          f"{ev_sum}: {ex['evaluation_transitions'] == ev_sum}")
    print(f"   updates {ex['learner_updates']} gradient {ex['gradient_updates']} replayed {ex['replayed_transitions']} "
          f"imagined {ex['imagined_model_transitions']}")
    print(f"   frozen evaluations: {sum(e['frozen'] and e['knowledge_state_unchanged'] for e in evs)}/{len(evs)} "
          f"frozen with knowledge state unchanged; targets {[e['targets'] for e in evs]}")
    print(f"   compute: CPU {c['cpu_seconds'] / 3600:.2f} h, wall {c['wall_clock_seconds'] / 3600:.2f} h, training FLOPs "
          f"{c['training_flops']:.3e}, inference {c['inference_flops']:.3e}, peak RSS {c['peak_rss_bytes'] / 1e9:.2f} GB, "
          f"affinity {c['cpu_affinity']}, steady {end['steady_active_transitions_per_s']:.1f} transitions/s; evaluation "
          f"wall per checkpoint {min(e['evaluator']['wall_s'] for e in evs) / 60:.1f}-{max(e['evaluator']['wall_s'] for e in evs) / 60:.1f} min")
    for k, v in (("cpu_s", c["cpu_seconds"]), ("wall_s", c["wall_clock_seconds"]), ("tf", c["training_flops"]),
                 ("inf", c["inference_flops"]), ("trans", ex["agent_environment_transitions"]),
                 ("grad", ex["gradient_updates"])):
        tot[k] += v
    # adapter 6.0 drop accounting from the checkpoint's own counters
    for row in CK[run]:
        if row["n"] == 0:
            continue
        learned = row["observed"] - row["seg_dropped"] - row["open_steps"] - row["ready_steps"]
        print(f"   ckpt@{row['n']:>8d}: observed {row['observed']} (== record active {row['rec_active']}: "
              f"{row['observed'] == row['rec_active']}); dropped {row['seg_dropped']} ({100 * row['seg_dropped'] / row['observed']:.2f}%); "
              f"open {row['open_steps']}; learned = observed - dropped - open - ready = {learned} = 32 x {learned / 32:g} "
              f"(integer rows: {learned % 32 == 0}); updates {row['updates']} (record {row['rec_updates']}); "
              f"rows/update {learned / 32 / row['updates']:.1f}; Adam steps per learned transition "
              f"{row['gradient_updates'] / learned:.2e}")
print(f"== cam60 totals: CPU {tot['cpu_s'] / 3600:.2f} h, wall {tot['wall_s'] / 3600:.2f} h, training FLOPs "
      f"{tot['tf']:.3e} ({tot['tf'] / 3:.3e} per seed), inference {tot['inf']:.3e}, transitions {tot['trans']}, "
      f"gradient updates {tot['grad']}; summary.json accounting: {S['accounting']['cam60']}")

print("== cam (adapter 5.0), for the '482 updates' comparison")
for s in (0, 1, 2):
    recs, ok, _ = load(f"cam-s{s}")
    end = recs[-1]
    ex = end["experience"]["run"]
    print(f"   cam-s{s}: chain {ok}; active {ex['agent_environment_transitions']} updates {ex['learner_updates']} gradient "
          f"{ex['gradient_updates']} replayed {ex['replayed_transitions']} Adam steps per active transition "
          f"{ex['gradient_updates'] / ex['agent_environment_transitions']:.2e}; training FLOPs {end['compute']['training_flops']:.3e}")
