"""Report descriptive paired t intervals over independent training or environment seeds."""

from pathlib import Path
import json
import numpy as np
from scipy.stats import t


def read(name):
    return list(json.loads(Path("records", name + ".json").read_text()).values())


def get(data, path):
    def lookup(node):
        for p in path.split("/"):
            node = node[p]
        return node

    return np.array([lookup(s) for s in data])


def describe(label, values):
    x = np.asarray(values)
    n = len(x)
    m = x.mean()
    r = t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    print(f"{label:44} {m:.6f} [{m-r:.6f}, {m+r:.6f}]  n={n}")


def compare(d, left, right=None):
    if right is None:
        describe(left, get(d, left))
    else:
        describe(f"{left} minus {right}", get(d, left) - get(d, right))


def summary():
    d = read("control")
    for env in ("matched", "continuous", "rotation"):
        for n in ("4", "16", "64", "256"):
            compare(d, f"{env}/{n}/active")
        for alt in (
            "random",
            "gauss_same_probe",
            "largest_variance",
            "sign",
            "smoothed",
            "shuffle",
            "raw",
        ):
            compare(d, f"{env}/256/{alt}", f"{env}/256/active")
        for n in ("4", "64"):
            compare(d, f"{env}/{n}/active", f"{env}/256/active")
    d = read("feedback")
    for env in ("matched", "continuous", "rotation"):
        for model in (
            "particles_0_1",
            "revise_0_1",
            "revise_1_1",
            "gauss_1_1",
            "scratch_1_1",
            "shuffled_1_1",
            "particles_1_1",
            "revise_1_0",
        ):
            compare(d, f"{env}/{model}/cost")
        compare(d, f"{env}/revise_0_1/cost", f"{env}/revise_1_1/cost")
    d = read("streams")
    for method in ("reset", "permuted", "gaussian"):
        compare(d, method + "/cost", "continual/cost")
    compare(d, "continual/cost")
    d = read("command")
    for method in ("static", "diagnostic", "filter", "bandit"):
        compare(d, "stream/" + method + "/overall")
    for dom in ("swapped", "aligned", "recoded"):
        compare(d, "full/" + dom + "_diagnose_2/4/novel", "full/" + dom + "_active_2/4/novel")
    d = read("recall")
    for arm in ["frozen", "frozen5", "last"]:
        compare(d, "library/novel", arm + "/novel")
        compare(d, "library/live", arm + "/live")
    d = read("hybrid")
    for env, metric in zip(("plant", "laws", "codec"), ("cost", "mse", "fraction")):
        for k in ("1", "2"):
            compare(d, f"{env}/particles/{k}/mixed/{metric}")
            compare(d, f"{env}/variance/{k}/mixed/{metric}")
    d = read("recurrent")
    for env in ("practice", "laws", "plant", "codec"):
        for m in [
            "full",
            "full0",
            "bayes",
            "reset",
            "full_gain",
            "bayes_design",
            "full_design",
            "full_shuffled",
        ]:
            print(
                env,
                m,
                "MSE",
                np.mean(
                    [[v["domains"][env][m][str(k)]["mse"] for k in (0, 1, 2, 4, 8)] for v in d], 0
                ).round(6),
            )

        def col(arm, k):
            return get(d, f"domains/{env}/{arm}/{k}/mse")

        describe(env + " start error advantage", col("full0", 0) - col("full", 0))
        describe(
            env + " difference of gains 0 to 8",
            col("full", 0) - col("full", 8) - col("full0", 0) + col("full0", 8),
        )
        describe(env + " training vs init at 8", col("full0", 8) - col("full", 8))
        for a in ("once", "blind", "static", "replay", "absolute"):
            compare(d[:3], f"domains/{env}/{a}/8/mse", f"domains/{env}/full/8/mse")
    print(
        "Final training CPU seconds",
        sum(
            sum(info["cpu"] for info in seed["training"].values() if info["updates"] == 2048)
            for seed in d
        ),
    )


if __name__ == "__main__":
    summary()
