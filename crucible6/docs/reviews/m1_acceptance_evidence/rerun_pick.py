"""Random ~10% unit selection per E-id (os.urandom-seeded SystemRandom; the picks are recorded)."""
import json, random
R = random.SystemRandom()
E1_units = ["long-default-4050000"] + [f"w-{c}-{s}" for c, s in []]
picks = {
  "E2": sorted(R.sample(range(55), 6)),          # world index in seed order (30 default, 10 dense, 10 ood_chem, 5 large)
  "E10": sorted(R.sample(range(55), 6)),
  "E1": sorted(R.sample(range(13), 2)),          # unit index in task order (0 = long run, then 12 worlds)
  "E12": sorted(R.sample(range(12), 2)),
  "E6": {"train": sorted(R.sample(range(1000), 100)), "heldout": sorted(R.sample(range(200), 20)),
         "ood": sorted(R.sample(range(200), 20))},
}
print(json.dumps(picks))
