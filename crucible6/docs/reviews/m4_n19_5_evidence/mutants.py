"""Reviewer: mutation check of the N19.5 tests. Each mutant is a copy of crucible6/src with one change to t5c.py or
tester.py; the new and changed science tests run against it (PYTHONPATH = the mutant). A mutant that passes every
test is a wrong implementation the tests cannot see.
Usage: python mutants.py <crucible6 dir> <scratch dir> out.json"""
import json, os, shutil, subprocess, sys

C6, SCR, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
T5 = "src/crucible6/evalx/science/t5c.py"
TS = "src/crucible6/evalx/science/tester.py"
MUTANTS = {
    "TAU_MAX 0.35 -> 0.7": (T5, "TAU_MAX = 0.35", "TAU_MAX = 0.7"),
    "no heterogeneity rule": (T5, "TAU_MAX = 0.35", "TAU_MAX = 1e9"),
    "ALPHA 0.002 -> 0.01": (T5, "ALPHA = 0.002\nE_MIN", "ALPHA = 0.01\nE_MIN"),
    "E_MIN 16 -> 8": (T5, "E_MIN = 16", "E_MIN = 8"),
    "G_MIN 3 -> 2": (T5, "G_MIN = 3.0", "G_MIN = 2.0"),
    "skill one-sided 97.5% -> 95%": (T5, "SKILL_LEVEL = 0.975", "SKILL_LEVEL = 0.95"),
    "no CR2 adjustment": (T5, "adj = 1.0 / np.maximum(1e-9, 1.0 - e_ / E)", "adj = np.ones_like(e_)"),
    "no binomial SE floor": (T5, "se = max(math.sqrt(V), math.sqrt(p * (1.0 - p) / E))", "se = math.sqrt(V)"),
    "df G_eff - 1 -> G_eff": (T5, "df = max(1.0, out[\"g_eff\"] - 1.0)", "df = max(1.0, out[\"g_eff\"])"),
    "every valid case is an episode": (T5, "start[1:] &= ~valid[:-1]", "pass"),
    "episode outcome = last case": (T5, "        start = valid.copy()\n        start[1:] &= ~valid[:-1]",
                                    "        start = valid.copy()\n        start[:-1] &= ~valid[1:]"),
    "hash filter ignored in episodes": (T5, "    if author_hashes and valid.any():", "    if False:"),
    "agent exclusion ignored in episodes": (T5, "    if np.asarray(alive).any() and valid.any():", "    if False:"),
    "INCONCLUSIVE scored SUPPORTED (tester)": (TS, "row[\"verdict\"], row[\"detail\"] = INCONCLUSIVE, r[\"reason\"]",
                                               "row[\"verdict\"] = \"SUPPORTED\""),
    "learning ignores an abstaining source": (TS, "            if inc:\n", "            if False:\n"),
    "natural-only e9 keeps the pooled headline": (TS, "if self.mode == \"natural\" or (self.mode == \"e9\" and "
                                                      "set(self.mix) == {\"natural\"}):",
                                                  "if self.mode == \"natural\":"),
    "COND-REFUTED ignores T5c": (TS, "            if ok and r[\"calibration_rejects\"] and r[\"hits_below_p\"]:\n"
                                     "                row[\"detail\"] = COND_REFUTED\n", ""),
    "learning bank size unchecked": (TS, "                if got != want:", "                if False:"),
}
TESTS = ["tests/test_evalx_t5c.py", "tests/test_evalx_science.py", "tests/test_evalx_science_natural.py",
         "tests/test_evalx_science_e9.py"]


def main():
    res = {}
    for name, (f, old, new) in MUTANTS.items():
        d = os.path.join(SCR, "mut", "".join(ch if ch.isalnum() else "_" for ch in name))
        if os.path.exists(d):
            shutil.rmtree(d)
        shutil.copytree(os.path.join(C6, "src"), os.path.join(d, "src"),
                        ignore=shutil.ignore_patterns("__pycache__"))
        p = os.path.join(d, f)
        s = open(p).read()
        assert s.count(old) == 1, (name, s.count(old))
        open(p, "w").write(s.replace(old, new))
        env = dict(os.environ, PYTHONPATH=os.path.join(d, "src"), CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-n", "7", "-x", *TESTS],
                           cwd=C6, env=env, capture_output=True, text=True)
        tail = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-300:]
        fails = [ln for ln in r.stdout.splitlines() if ln.startswith("FAILED")]
        res[name] = {"killed": r.returncode != 0, "summary": tail, "failed": fails[:5]}
        print(f"{name:45s} {'KILLED' if r.returncode else 'SURVIVED'}  {tail}", flush=True)
        shutil.rmtree(d)
    json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
