"""Matched observation representations for the numerical learners (spec section 5 / 10, representation comparison).

Every text a ServiceLab learner can see (objectives, observations) is one row of a frozen table; a learner receives
the row index and looks the vector up inside its own network (``amago_ext.encoders``), so the replay stores integers
and the *only* thing that differs between arms is the table:

==========  =====================================================================================================
``pca``     the previous Path B representation: fixed PCA of Ornith's 12288-d embedding (obs 128-d, goal 32-d),
            the exact projection Path B used (``emb/servicelab_ornith.pt.proj-128-32-64.pkl``).
``full``    Ornith's full 12288-d embedding (CAM Live's ``embed``: mean-pooled taps 15/23/31, standardised); the
            learner's first layer is a trainable projection, i.e. representation C (learned, decision-oriented)
            trained end-to-end by the RL objective.
``parsed``  a structured parse of the visible text only (event type, component, variant, listed prerequisites,
            acceptance reading, verified outcomes; goal = feature identity). Diagnostic control: all decision-
            relevant information of the observation, cleanly separated, but no pretrained semantics (it cannot
            know that "page caching" refers to the cache component). Never contains hidden world parameters.
``random``  a fixed random 128-d Gaussian vector per text: text identity without structure or semantics.
``none``    all-zero (observation-free control; the learner still sees previous action and reward).
==========  =====================================================================================================

Build: ``python -m cam_numerical.reps`` writes ``$CAM_NUM_HOME/data/reps/<name>.npz``.
"""
from __future__ import annotations

import hashlib
import pickle
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from . import HOME

EMB = HOME / "data" / "emb" / "servicelab_ornith.pt"
PROJ = HOME / "data" / "emb" / "servicelab_ornith.pt.proj-128-32-64.pkl"
OUT = HOME / "data" / "reps"
INVALID_TEXT = "invalid action"         # generated actions only; numerical learners choose from the candidate set


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def inventory() -> List[str]:
    from cam_reuse.envs.servicelab import text_inventory
    texts = text_inventory(informative=True)
    return texts


# ------------------------------------------------------------------------------------------------------- parsed
def _parsed_obs(text: str) -> np.ndarray:
    import lc_env  # type: ignore
    names, feats = lc_env.NAMES, lc_env.FEATURE_NAMES
    allv = [v for c in names for v in lc_env.VARIANTS[c]]
    ev = ["init", "doc", "installed", "already", "dependency", "incompatible", "invalid"]
    x: Dict[str, np.ndarray] = {
        "event": np.zeros(len(ev)), "comp": np.zeros(8), "variant": np.zeros(len(allv)), "prereq": np.zeros(8),
        "missing": np.zeros(8), "reading": np.zeros(2), "rfeat": np.zeros(8), "comp_ok": np.zeros(1),
        "feat_ok": np.zeros(1)}

    def comp(c: str) -> None:
        x["comp"][names.index(c)] = 1

    def var(v: str) -> None:
        x["variant"][allv.index(v)] = 1

    if text.startswith("Nothing is installed yet"):
        x["event"][0] = 1
    elif " documentation: " in text:
        c, rest = text.split(" documentation: ", 1)
        x["event"][1] = 1
        comp(c)
        if rest.startswith("requires "):
            for p in rest[len("requires "):].split(" and "):
                x["prereq"][names.index(p)] = 1
    elif m := re.match(r"(.+) is already installed \((.+)\); nothing changed", text):
        x["event"][3] = 1
        comp(m[1]); var(m[2])
    elif m := re.match(r"installing (.+) \((.+)\) failed: dependency error(?:: (.+) is not installed)?$", text):
        x["event"][4] = 1
        comp(m[1]); var(m[2])
        if m[3]:
            x["missing"][names.index(m[3])] = 1
    elif m := re.match(r"installing (.+) \((.+)\) failed: incompatible with this environment$", text):
        x["event"][5] = 1
        comp(m[1]); var(m[2])
    elif m := re.match(r"(.+) \((.+)\) installed; health check passed", text):
        x["event"][2] = 1
        comp(m[1]); var(m[2])
        if r := re.search(r"acceptance check \((.+)\): (\d) of (\d) tests pass", text):
            x["rfeat"][feats.index(r[1])] = 1
            x["reading"][:] = (int(r[2]) / int(r[3]), int(r[3]) / 2.0)
        x["comp_ok"][0] = float("verified: component healthy" in text)
        x["feat_ok"][0] = float("verified: feature check passed" in text)
    elif text.startswith(INVALID_TEXT):
        x["event"][6] = 1
    else:
        return None  # not an observation text (objective / action / tools text)
    return np.concatenate(list(x.values())).astype(np.float32)


def _parsed_goal(text: str) -> np.ndarray:
    import lc_env  # type: ignore
    g = np.zeros(16, np.float32)
    if m := re.match(r"Get the '(.+)' feature of the service working", text):
        g[lc_env.FEATURE_NAMES.index(m[1])] = 1
    elif m := re.match(r"Get the '(.+)' component of the service installed", text):
        g[8 + lc_env.NAMES.index(m[1])] = 1
    else:
        return None
    return g


# ------------------------------------------------------------------------------------------------------- build
def build(out: Path = OUT) -> Dict[str, Path]:
    import torch
    texts = inventory() + [INVALID_TEXT]
    texts = list(dict.fromkeys(texts))
    cache = torch.load(EMB, map_location="cpu", weights_only=False)["cache"]
    missing = [t for t in texts if sha(t) not in cache and t != INVALID_TEXT]
    if missing:
        raise SystemExit(f"{len(missing)} texts missing from the embedding cache, e.g. {missing[:3]}")
    d = 12288
    E = np.stack([cache[sha(t)].float().numpy() if t != INVALID_TEXT else np.zeros(d, np.float32) for t in texts])
    proj = pickle.load(open(PROJ, "rb"))

    def pj(name: str) -> np.ndarray:
        p = proj[name]
        return (((E - p["mean"]) @ p["basis"]) / p["scale"]).astype(np.float32)

    parsed_o = [_parsed_obs(t) for t in texts]
    parsed_g = [_parsed_goal(t) for t in texts]
    po = np.stack([v if v is not None else np.zeros(67, np.float32) for v in parsed_o])
    pg = np.stack([v if v is not None else np.zeros(16, np.float32) for v in parsed_g])
    rng_rows = []
    for t in texts:
        g = np.random.default_rng(int(sha("random-rep:" + t)[:15], 16))
        rng_rows.append(g.standard_normal(128).astype(np.float32))
    R = np.stack(rng_rows)
    tables = {
        "pca": (pj("obs"), pj("goal")),
        "full": (E.astype(np.float16), E.astype(np.float16)),
        "parsed": (po, pg),
        "random": (R, R[:, :32].copy()),
        "none": (np.zeros((len(texts), 1), np.float32), np.zeros((len(texts), 1), np.float32)),
    }
    # action tables: one row per ServiceLab action, in the environment's candidate order (semantic action heads)
    from cam_reuse.envs.servicelab import ServiceLabTask, FEATURES
    cands = ServiceLabTask(0, FEATURES[0], 20).candidates()
    A = np.stack([cache[sha(c.text)].float().numpy() for c in cands])
    import lc_env  # type: ignore
    allv = [v for c in lc_env.NAMES for v in lc_env.VARIANTS[c]]
    PA = np.zeros((len(cands), 2 + 8 + len(allv)), np.float32)
    for i, c in enumerate(cands):
        PA[i, 0 if c.op == "inspect" else 1] = 1
        PA[i, 2 + lc_env.NAMES.index(c.args["component"])] = 1
        if c.op == "install":
            PA[i, 10 + allv.index(c.args["variant"])] = 1
    RA = np.stack([np.random.default_rng(int(sha("random-act:" + c.text)[:15], 16)).standard_normal(64)
                   for c in cands]).astype(np.float32)
    p_act = proj["act"]
    acts = {"pca": (((A - p_act["mean"]) @ p_act["basis"]) / p_act["scale"]).astype(np.float32),
            "full": A.astype(np.float16), "parsed": PA, "random": RA, "none": np.zeros((len(cands), 1), np.float32)}
    out.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, (o, g) in tables.items():
        p = out / f"{name}.npz"
        np.savez(p, texts=np.array(texts, dtype=object), obs=o, goal=g, act=acts[name],
                 act_texts=np.array([c.text for c in cands], dtype=object))
        paths[name] = p
    n_obs = sum(v is not None for v in parsed_o)
    n_goal = sum(v is not None for v in parsed_g)
    print(f"{len(texts)} texts ({n_obs} observation, {n_goal} objective); tables -> {out}")
    return paths


class TextIndex:
    """text -> row of every table (shared by the environment and the encoder)."""

    def __init__(self, path: Path = OUT / "none.npz"):
        texts = np.load(path, allow_pickle=True)["texts"].tolist()
        self.texts = texts
        self.index = {t: i for i, t in enumerate(texts)}

    def __call__(self, text: str) -> int:
        try:
            return self.index[text]
        except KeyError:
            if text.startswith(INVALID_TEXT):
                return self.index[INVALID_TEXT]
            raise KeyError(f"text outside the representation inventory: {text!r}")


if __name__ == "__main__":
    build(Path(sys.argv[1]) if len(sys.argv) > 1 else OUT)
