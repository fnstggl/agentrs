"""Forgetting / drift probe for consolidated adapters (CAM Reuse): what does a LoRA trained on ServiceLab experience do
to capabilities that have nothing to do with ServiceLab? Three measures, each base model vs adapter, greedy decoding,
thinking off:

1. exact-answer tasks (programmatic, seeded): multi-digit arithmetic, alphabetical sorting, small word problems;
   accuracy by exact match of the final line;
2. tool use outside ServiceLab: an unrelated tool (``get_weather(city)``) offered through Ornith's chat template;
   share of answers that are a valid native call with the right city;
3. drift on general text: mean per-token KL(base || adapter) under teacher forcing on held-out passages (CAM Live's
   documentation and source files, which no consolidation saw).

    python capability_probe.py --adapters NAME=DIR[,DIR..] ... --out probe.json     (DIR = a per-world adapter dir)
"""
from __future__ import annotations

import argparse
import glob
import json
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

import torch  # noqa: E402

import cam_reuse  # noqa: E402
from cam_reuse.path_a.ornith_policy import OrnithPolicy, parse_call  # noqa: E402

WEATHER_TOOL = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city.",
                 "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
CITIES = ["Paris", "Tokyo", "Nairobi", "Lima", "Oslo", "Cairo", "Toronto", "Mumbai", "Sydney", "Reykjavik",
          "Santiago", "Seoul", "Lagos", "Vienna", "Hanoi", "Denver", "Lisbon", "Manila", "Accra", "Zurich"]


def tasks(n: int = 60, seed: int = 7):
    r = random.Random(seed)
    out = []
    words = ["pear", "apple", "fig", "kiwi", "mango", "plum", "grape", "lemon", "cherry", "date", "melon", "lime"]
    for i in range(n):
        k = i % 3
        if k == 0:
            a, b = r.randint(12, 99), r.randint(12, 99)
            out.append((f"Compute {a} * {b}. Answer with only the number.", str(a * b)))
        elif k == 1:
            ws = r.sample(words, 4)
            out.append((f"Sort these words alphabetically: {', '.join(ws)}. Answer with only the sorted words separated "
                        f"by commas.", ", ".join(sorted(ws))))
        else:
            a, b, c = r.randint(5, 30), r.randint(1, 4), r.randint(1, 9)
            out.append((f"A box holds {a} pens. {b} people each take {c} pens. How many pens are left? Answer with only "
                        f"the number.", str(a - b * c)))
    return out


def passages(n: int = 40, max_chars: int = 900):
    root = cam_reuse.REPO / "cam_live"
    files = sorted(glob.glob(str(root / "docs" / "*.md")))[:20] + sorted(glob.glob(str(root / "src" / "cam_live" / "*.py")))[:20]
    out = []
    for f in files:
        t = Path(f).read_text(errors="ignore")
        if len(t) > 2000:
            out.append(t[1000:1000 + max_chars])
        if len(out) >= n:
            break
    return out


@torch.no_grad()
def kl_drift(P: OrnithPolicy, texts, adapter_name: str) -> float:
    tot, n = 0.0, 0
    for t in texts:
        ids = P.tok(t, return_tensors="pt").input_ids[:, :256].to(P.device)
        with P.model.disable_adapter():
            lb = P.model(input_ids=ids, use_cache=False).logits[0, :-1].float().log_softmax(-1)
        P.model.set_adapter(adapter_name)
        la = P.model(input_ids=ids, use_cache=False).logits[0, :-1].float().log_softmax(-1)
        tot += float((lb.exp() * (lb - la)).sum(-1).sum())
        n += lb.shape[0]
    return tot / max(1, n)


def evaluate(P: OrnithPolicy, adapter: str, T, texts) -> dict:
    use = adapter != "base"
    if use:
        P.model.set_adapter(adapter)
    prompts = [P.tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False) for q, _ in T]
    acc = []
    for i in range(0, len(prompts), 30):
        gens = P.generate(prompts[i:i + 30], max_new_tokens=48, temperature=0.0, logprobs=False, adapter=use)
        for g, (_, ans) in zip(gens, T[i:i + 30]):
            txt = P.tok.decode(g.token_ids, skip_special_tokens=True).strip()
            last = [l for l in txt.split("\n") if l.strip()]
            acc.append(float(bool(last) and last[-1].strip().rstrip(".") == ans))
    tp = [P.tok.apply_chat_template([{"role": "user", "content": f"What is the weather in {c} right now?"}],
                                    tools=WEATHER_TOOL, tokenize=False, add_generation_prompt=True, enable_thinking=False)
          for c in CITIES]
    gens = P.generate(tp, max_new_tokens=96, temperature=0.0, logprobs=False, adapter=use)
    ok = []
    for g, c in zip(gens, CITIES):
        call = parse_call(g.text)
        ok.append(float(bool(call) and call["name"] == "get_weather" and
                        str(call["arguments"].get("city", "")).strip().lower() == c.lower()))
    res = {"task_acc": sum(acc) / len(acc), "tool_ok": sum(ok) / len(ok)}
    if use:
        res["kl_drift"] = kl_drift(P, texts, adapter)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapters", nargs="+", required=True, help="SET=DIR[,DIR...] (per-world adapter dirs)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from peft import PeftModel
    P = OrnithPolicy("cuda")
    T, texts = tasks(), passages()
    results = {"base": evaluate(P, "base", T, texts)}
    print("base", results["base"], flush=True)
    first = True
    for spec in a.adapters:
        name, dirs = spec.split("=", 1)
        for d in dirs.split(","):
            if not Path(d, "adapter_config.json").exists():
                continue
            an = f"{name}__{Path(d).name}"
            if first:
                P.model = PeftModel.from_pretrained(P.model, d, adapter_name=an)
                P.peft = True
                first = False
            else:
                P.model.load_adapter(d, adapter_name=an)
            P.model.eval()
            t0 = time.time()
            results[an] = evaluate(P, an, T, texts)
            print(an, results[an], f"{time.time() - t0:.0f}s", flush=True)
            P.model.delete_adapter(an) if an != list(P.model.peft_config)[0] else None
            json.dump(results, open(a.out, "w"), indent=1)
    json.dump(results, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
