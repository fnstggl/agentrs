"""Does learned numerical knowledge improve actual decisions? (CAM Reuse, mechanism III.) At every decision the
acting policy samples N candidate calls; a selector picks one to execute:

  first     the first sample (= ordinary sampling; the reference)
  logprob   the sample Ornith itself finds most likely (mean token log-probability) - controls for any benefit of
            merely choosing among N samples
  value     the sample with the highest return-to-go predicted by the value head (train_value_head.py) from frozen
            Ornith's hidden state of (decision context, candidate) - learned numerical knowledge deciding

Same test instances, seeds and N for every selector; outcomes are the environments' verified ones.

    python eval_rerank.py --head head.pt --out DIR --families servicelab,workshop,mech --seeds 30000-30023 --n 4
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))

import torch  # noqa: E402

import cam_reuse  # noqa: E402,F401
from cam_reuse.envs.families import make_task  # noqa: E402
from cam_reuse.envs.textenv import run_episodes  # noqa: E402
from cam_reuse.lifetime import write_jsonl  # noqa: E402
from cam_reuse.path_a.ornith_policy import OrnithPolicy  # noqa: E402
from grpo_families import task_spec  # noqa: E402
from run_ornith_servicelab import parse_range  # noqa: E402
from train_value_head import Head  # noqa: E402


class Selector:
    def __init__(self, base: OrnithPolicy, n: int, mode: str, head=None, adapter: bool = False):
        self.base, self.n, self.mode, self.head, self.use_adapter = base, n, mode, head, adapter
        self.tok, self.thinking, self.peft = base.tok, base.thinking, base.peft
        self.scores = []

    def messages(self, *a):
        return self.base.messages(*a)

    def render(self, *a):
        return self.base.render(*a)

    @torch.no_grad()
    def _value(self, prompt, gen):
        h = self.head
        pid = self.tok(prompt, add_special_tokens=False).input_ids
        ids = torch.tensor([pid + (gen.token_ids[:160] or [self.tok.eos_token_id])], device="cuda")
        ctx = self.base.model.disable_adapter() if self.base.peft else torch.no_grad()
        with ctx:
            hs = self.base.model(input_ids=ids, output_hidden_states=True, use_cache=False, logits_to_keep=1).hidden_states
        x = torch.cat([hs[l][0, -1].float() for l in h["layers"]]).unsqueeze(0)
        x = (x - h["mu"]) / h["sd"]
        return float(h["model"](x)[0][0])

    def generate(self, prompts, **kw):
        kw = dict(kw)
        kw.pop("adapter_names", None)
        kw["adapter"] = self.use_adapter
        gens = self.base.generate([p for p in prompts for _ in range(self.n)], **kw)
        out = []
        for i, p in enumerate(prompts):
            cand = gens[i * self.n:(i + 1) * self.n]
            if self.mode == "first":
                k = 0
            elif self.mode == "logprob":
                k = max(range(self.n), key=lambda j: sum(cand[j].token_logprobs) / max(1, len(cand[j].token_logprobs)))
            else:
                v = [self._value(p, c) for c in cand]
                self.scores.append(v)
                k = max(range(self.n), key=lambda j: v[j])
            out.append(cand[k])
        return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--families", default="servicelab,workshop,mech")
    ap.add_argument("--seeds", default="30000-30023")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--modes", default="first,logprob,value")
    ap.add_argument("--adapter", default="", help="acting adapter (features are always frozen Ornith's)")
    ap.add_argument("--chunk", type=int, default=4)
    ap.add_argument("--seed", type=int, default=555)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    H = torch.load(a.head, weights_only=False)
    head = Head(H["d"], len(H["fail_classes"])).cuda()
    head.load_state_dict(H["state_dict"])
    head.eval()
    hd = {"model": head, "layers": H["layers"], "mu": H["mu"].cuda(), "sd": H["sd"].cuda()}
    base = OrnithPolicy("cuda", adapter_path=a.adapter or None)
    base.model.eval()
    done = set()
    if (out / "episodes.jsonl").exists():
        done = {(r["mode"], r["family"], r["seed"]) for l in open(out / "episodes.jsonl") for r in [json.loads(l)]}
    t0 = time.time()
    for mode in a.modes.split(","):
        sel = Selector(base, a.n, mode, hd, adapter=bool(a.adapter))
        items = [(f, s) for f in a.families.split(",") for s in parse_range(a.seeds) if (mode, f, s) not in done]
        for ci in range(0, len(items), a.chunk):
            part = items[ci:ci + a.chunk]
            specs = [task_spec(f, s) for f, s in part]
            tasks = [make_task(f, s, sp["variant"]) for (f, s), sp in zip(part, specs)]
            eps = run_episodes(sel, tasks, adapter=bool(a.adapter), seed=a.seed * 1000 + ci, logprobs=True)
            write_jsonl(out / "episodes.jsonl", [dict(mode=mode, arm=mode, family=f, seed=s, rep=0, **ep.summary())
                                                 for (f, s), ep in zip(part, eps)])
            print(f"[rerank] {mode} {ci + len(part)}/{len(items)} {time.time() - t0:.0f}s", flush=True)
    json.dump(vars(a), open(out / "run.json", "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
