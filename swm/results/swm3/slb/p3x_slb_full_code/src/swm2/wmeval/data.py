"""Corpus of logged AutomationBench transitions for the offline world-model evaluation (``swm2.wmeval``).

Everything here is $0: it only reads saved episode traces (``episodes/epNNNN.json`` of a saved system, or gzipped
single-episode traces) and writes a compact copy under ``results/swm3/wmeval/data/``. Nothing of a task definition
is read: only what the agent did and what the environment answered.

A ``Step`` is one executed tool call: the world-model action key and args (``swm2.envs.ab.ab_action_key``), the
binary outcome, the response shape, the raw observation (context features are derived from *preceding* observations
only -- see ``swm2.wmeval.context``) and, when the trace has it, the live world model's logged prediction.
"""
from __future__ import annotations

import dataclasses
import gzip
import io
import json
import re
import tarfile
from pathlib import Path
from typing import Any, Iterable, Iterator

from swm2.envs.ab import ab_action_key
from swm2.wm.features import classify_obs

MAIN = Path("/Users/beckettzahedi/Projects/agentrs/swm/results/p2_dev/acceptance")
DIAG = Path("/Users/beckettzahedi/Projects/agentrs-swm3-diag/swm/results/swm3/diag1/traces")
N_STREAM_R2 = 40  # the first 40 episodes of every round2 probe_learned_* system are copies of the stream


@dataclasses.dataclass
class Step:
    source: str  # which saved system / arm
    episode: str  # globally unique episode id: "<source>/<episode>"
    task: str  # task ref (bootstrap cluster)
    step: int
    turn: int
    tool: str  # api_fetch | api_search | base64_encode | ...
    action: str  # world-model action key
    args: dict[str, Any]  # world-model args
    ok: bool
    status: str  # "ok" | "err" (binary form of status_detail)
    status_detail: str  # classify_obs status ("ok" | "err:<template>")
    shape: str
    obs: str
    logged: dict[str, Any] | None = None  # live world model's sealed prediction {"value","p","abstained"}
    synthetic: bool = False

    @property
    def uid(self) -> str:
        return f"{self.episode}:{self.step}"


@dataclasses.dataclass
class Episode:
    source: str
    episode: str
    task: str
    order: int  # position in its source (time order)
    steps: list[Step]
    success: bool | None = None
    score: float | None = None

    def to_json(self) -> dict[str, Any]:
        return {"source": self.source, "episode": self.episode, "task": self.task, "order": self.order,
                "success": self.success, "score": self.score,
                "steps": [{"step": s.step, "turn": s.turn, "tool": s.tool, "action": s.action, "args": s.args,
                           "ok": s.ok, "obs": s.obs, "logged": s.logged} for s in self.steps]}

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> "Episode":
        steps = [make_step(d["source"], d["episode"], d["task"], s["step"], s["turn"], s["tool"], s["action"],
                           s["args"], s["ok"], s["obs"], s.get("logged")) for s in d["steps"]]
        return cls(d["source"], d["episode"], d["task"], d["order"], steps, d.get("success"), d.get("score"))


def make_step(source: str, episode: str, task: str, step: int, turn: int, tool: str, action: str,
              args: dict[str, Any], ok: bool, obs: str, logged: dict[str, Any] | None = None,
              synthetic: bool = False) -> Step:
    detail, shape, _ = classify_obs(obs)
    # ``status`` is the world model's own label (``classify_obs``: "ok" unless the observation is an error), made
    # binary; the environment's ``ok`` flag is kept too (they differ on 63 of 28k logged calls).
    return Step(source, episode, task, int(step), int(turn), tool, action, args, bool(ok),
                "ok" if detail == "ok" else "err", detail, shape, obs, logged, synthetic)


def episode_from_trace(source: str, d: dict[str, Any], order: int, name: str | None = None) -> Episode:
    ep_id = f"{source}/{name or d.get('episode')}"
    task = str(d.get("ref") or d.get("episode"))
    logged = {}
    for s in ((d.get("wm") or {}).get("steps") or []):
        p = (s.get("prediction") or {}).get("status")
        if p is not None:
            logged[s.get("step")] = {"value": p.get("value"), "p": p.get("p"), "abstained": bool(p.get("abstained"))}
    steps = []
    for tr in d.get("transitions") or []:
        key, wargs = ab_action_key(str(tr.get("action")), tr.get("args") or {})
        steps.append(make_step(source, ep_id, task, tr.get("step", len(steps)), tr.get("turn", 0),
                               str(tr.get("action")), key, wargs, bool(tr.get("ok")),
                               str(tr.get("observation") or ""), logged.get(tr.get("step"))))
    fb = d.get("feedback") or {}
    return Episode(source, ep_id, task, order, steps, fb.get("success"), fb.get("score"))


def load_system(source: str, directory: Path, skip: int = 0) -> list[Episode]:
    out = []
    files = sorted(Path(directory).glob("episodes/ep*.json"))
    for i, f in enumerate(files):
        if i < skip:
            continue
        out.append(episode_from_trace(source, json.loads(f.read_text()), i))
    return out


def load_gz_dir(prefix: str, directory: Path) -> list[Episode]:
    out = []
    for arm in sorted(p for p in Path(directory).iterdir() if p.is_dir()):
        for i, f in enumerate(sorted(arm.glob("*.json.gz"))):
            with gzip.open(f, "rt") as fh:
                out.append(episode_from_trace(f"{prefix}_{arm.name}", json.load(fh), i, f.name[:-8]))
    return out


def load_tar(prefix: str, path: Path) -> list[Episode]:
    out = []
    with tarfile.open(path) as tf:
        members = sorted((m for m in tf.getmembers() if m.name.endswith(".json.gz")), key=lambda m: m.name)
        for i, m in enumerate(members):
            arm = Path(m.name).parent.name
            raw = tf.extractfile(m).read()
            d = json.load(io.TextIOWrapper(gzip.GzipFile(fileobj=io.BytesIO(raw))))
            out.append(episode_from_trace(f"{prefix}_{arm}", d, i, Path(m.name).name[:-8]))
    return out


def ingest() -> list[Episode]:
    """Read every saved trace named in the task brief (read-only)."""
    r2 = MAIN / "round2" / "A" / "ab_live"
    eps = load_system("r2_stream", r2 / "system")
    for d in sorted(r2.glob("probe_*")):
        skip = N_STREAM_R2 if d.name.startswith("probe_learned") else 0
        eps += load_system("r2_" + d.name, d, skip=skip)
    eps += load_system("a_stream", MAIN / "A" / "ab_live" / "system")
    tar = MAIN / "A_taskablation" / "traces.tar.gz"
    if tar.exists():
        eps += load_tar("abl", tar)
    if DIAG.exists():
        eps += load_gz_dir("diag", DIAG)
    return eps


def save_corpus(eps: Iterable[Episode], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as fh:
        for e in eps:
            fh.write(json.dumps(e.to_json(), sort_keys=True) + "\n")


def load_corpus(path: Path) -> list[Episode]:
    with gzip.open(path, "rt") as fh:
        return [Episode.from_json(json.loads(line)) for line in fh if line.strip()]


def corpus(out: Path, rebuild: bool = False) -> list[Episode]:
    """The compact corpus under ``<out>/data/corpus.jsonl.gz`` (built from the saved traces on first use)."""
    path = Path(out) / "data" / "corpus.jsonl.gz"
    if rebuild or not path.exists():
        save_corpus(ingest(), path)
    return load_corpus(path)


def by_source(eps: Iterable[Episode]) -> dict[str, list[Episode]]:
    out: dict[str, list[Episode]] = {}
    for e in eps:
        out.setdefault(e.source, []).append(e)
    for v in out.values():
        v.sort(key=lambda e: e.order)
    return out


def steps_of(eps: Iterable[Episode]) -> Iterator[Step]:
    for e in eps:
        yield from e.steps


_SCALAR = (str, int, float, bool)


def arg_pattern(args: dict[str, Any]) -> str:
    """Argument-NAME pattern of a world-model args dict: sorted names of params/body fields and the number of path
    ids (values are never part of the pattern; ``service``/``method`` are already in the action key)."""
    parts = []
    path = args.get("path")
    if isinstance(path, dict) and path:
        parts.append(f"path#{len(path)}")
    for k in ("params", "body"):
        v = args.get(k)
        if isinstance(v, dict):
            parts.append(k + "{" + ",".join(sorted(map(str, v))[:24]) + "}")
        elif v is not None:
            parts.append(k + ":" + type(v).__name__)
    for k in sorted(args):
        if k not in ("service", "method", "path", "params", "body", "query"):
            parts.append(k)
    return "|".join(parts)


_IDISH = re.compile(r"[0-9_@]")


def looks_like_id(v: Any) -> bool:
    if isinstance(v, bool) or v is None:
        return False
    if isinstance(v, int):
        return v > 999
    if not isinstance(v, str):
        return False
    s = v.strip()
    if not (3 <= len(s) <= 80) or " " in s:
        return False
    if s.lower() in ("true", "false", "null", "me"):
        return False
    if re.match(r"^\d{4}-\d{2}-\d{2}", s) or re.match(r"^[-+]?\d+(\.\d+)?$", s) and len(s) < 5:
        return False
    return bool(_IDISH.search(s))


def arg_ids(args: dict[str, Any]) -> list[tuple[str, str]]:
    """(where, id value) for every identifier-like value in the args: path ids and id-like params/body scalars."""
    out = []
    path = args.get("path")
    if isinstance(path, dict):
        out += [(f"path.{k}", str(v)) for k, v in path.items()]
    for k in ("params", "body"):
        v = args.get(k)
        if isinstance(v, dict):
            for kk, vv in v.items():
                if isinstance(vv, _SCALAR) and looks_like_id(vv) and (
                        str(kk).lower().endswith("id") or str(kk).lower() in ("channel", "user", "thread_ts")):
                    out.append((f"{k}.{kk}", str(vv)))
    return out
