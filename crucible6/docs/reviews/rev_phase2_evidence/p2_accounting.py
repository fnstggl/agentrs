"""WS-REV Phase 2 review: accounting identities from every completed run's run_end and evaluation records."""
import json, glob, os
ROOT = "/workspace/crucible6-runs/exp/phase2/runs"
tot = {}
for d in sorted(glob.glob(f"{ROOT}/*")):
    run = os.path.basename(d); arm = run.rsplit("-s", 1)[0]
    recs = [json.loads(l) for l in open(f"{d}/run_record.jsonl")]
    evs = [r for r in recs if r["record_type"] == "evaluation"]
    end = [r for r in recs if r["record_type"] == "run_end"]
    if not end:
        print(f"{run:22s} running (no run_end)"); continue
    e = end[0]; x = e["experience"]["run"]; c = e["compute"]
    ident = x["agent_environment_transitions"] + x["inactive_slot_steps"] == 2 * x["environment_ticks"]
    evsum = sum(v["evaluation_transitions"] for v in evs)
    print(f"{run:22s} active {x['agent_environment_transitions']:>10,} inactive {x['inactive_slot_steps']:>8,} ticks*2 ok {ident} "
          f"eval {x['evaluation_transitions']:>9,} (=sum evals {x['evaluation_transitions'] == evsum}) imagined {x['imagined_model_transitions']:>11,} "
          f"replayed {x['replayed_transitions']:>11,} grad {x['gradient_updates']:>7,} cpu_h {(c['cpu_seconds'] + (c.get('cpu_seconds_children') or 0))/3600:6.2f} "
          f"wall_h {c['wall_clock_seconds']/3600:5.2f} trainFLOPs {c.get('training_flops') or 0:.2e} rss {c['peak_rss_bytes']/1e9:.2f}GB term {e.get('termination_reason')}")
    t = tot.setdefault(arm, {"cpu_h": 0, "wall_h": 0, "tr": 0, "flops": 0, "imag": 0, "grad": 0})
    t["cpu_h"] += (c["cpu_seconds"] + (c.get("cpu_seconds_children") or 0)) / 3600; t["wall_h"] += c["wall_clock_seconds"] / 3600
    t["tr"] += x["agent_environment_transitions"]; t["flops"] += c.get("training_flops") or 0; t["imag"] += x["imagined_model_transitions"]
    t["grad"] += x["gradient_updates"]
print()
for a, t in tot.items():
    per = t["tr"] / 1e6
    print(f"{a:18s} cpu_h {t['cpu_h']:6.2f} wall_h {t['wall_h']:5.2f} transitions {t['tr']:,} trainFLOPs {t['flops']:.2e} imagined {t['imag']:,} grad {t['grad']:,} | "
          f"per 1e6 per seed: cpu_h {t['cpu_h']/per:.3f} FLOPs {t['flops']/per:.2e}")
print("sum cpu_h (complete runs):", round(sum(t["cpu_h"] for t in tot.values()), 2))
