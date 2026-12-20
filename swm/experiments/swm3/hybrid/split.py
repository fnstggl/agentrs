"""Fixed split for the hybrid (wake-sleep) research track on ConceptARC-100 (generated; mainlp). Seeded, written
before any run of the track. The learner never sees concept names, task ids, generator specs or test outputs.

    TARGET concepts (4): never in experience; tasks used for level C (zero-shot transfer) and level D (learning
                         speed on a new concept from K target tasks)
    FAMILIAR concepts (12): EVAL_B (6/concept, never experience), VAL_B (4/concept, reserved: confirmatory, run once),
                            EXPERIENCE pool (the rest, seeded order)
    TARGET tasks: EVAL_C (10/concept), VAL_C (5/concept, reserved), TARGET_STREAM (the rest: level-D experience)
Excluded: 9 tasks reusing an input grid of the original ConceptARC corpus.
"""
import hashlib, json, random
from pathlib import Path

D = Path("/home/user/carc/ca100")
SEED = "hybrid-ws-split-2026-12-20"
EXCL = {"Center14", "ExtendToBoundary28", "ExtendToBoundary55", "ExtendToBoundary96", "MoveToBoundary38",
        "MoveToBoundary83", "MoveToBoundary84", "TopBottom2D22", "TopBottom2D3"}


def build():
    T = json.loads((D / "tasks.json").read_text())
    concepts = sorted({m["concept"] for m in T.values()})
    rng = random.Random(SEED)
    target = sorted(rng.sample(concepts, 4))
    out = {"seed": SEED, "target_concepts": target, "familiar_concepts": [c for c in concepts if c not in target],
           "EVAL_B": [], "VAL_B": [], "EXPERIENCE": [], "EVAL_C": [], "VAL_C": [], "TARGET_STREAM": {}}
    for c in concepts:
        ids = sorted(t for t, m in T.items() if m["concept"] == c and t not in EXCL)
        rng.shuffle(ids)
        if c in target:
            out["EVAL_C"] += ids[:10]
            out["VAL_C"] += ids[10:15]
            out["TARGET_STREAM"][c] = ids[15:]
        else:
            out["EVAL_B"] += ids[:6]
            out["VAL_B"] += ids[6:10]
            out["EXPERIENCE"] += ids[10:]
    rng.shuffle(out["EXPERIENCE"])
    out["digest"] = hashlib.sha256(json.dumps(out, sort_keys=True).encode()).hexdigest()
    return out


if __name__ == "__main__":
    s = build()
    (D / "ws_split.json").write_text(json.dumps(s, indent=1))
    prior = json.loads((D / "selection.json").read_text())
    seen = set(prior["exp"]) | set(prior["held_B"]) | set(prior["held_C"]) | set(prior.get("stream", []))
    print({k: (len(v) if isinstance(v, list) else {kk: len(vv) for kk, vv in v.items()} if isinstance(v, dict) else v)
           for k, v in s.items() if k not in ("seed",)})
    print("target concepts:", s["target_concepts"])
    print("prior exposure (tasks run by earlier LLM rounds): EVAL_B", sum(t in seen for t in s["EVAL_B"]),
          "VAL_B", sum(t in seen for t in s["VAL_B"]), "EVAL_C", sum(t in seen for t in s["EVAL_C"]),
          "VAL_C", sum(t in seen for t in s["VAL_C"]), "EXPERIENCE", sum(t in seen for t in s["EXPERIENCE"]))
