"""G1 fix probe: does letting a Qwen3 reader think (chain of thought) before the constrained answer make it apply the
in-context policy? Thinking mode: free greedy generation of at most --think tokens inside <think>...</think>; the
think block is then closed if needed and the shared decoder scores the valid answers from there. Reads only stripped
views and the public (+ oracle) system text, like reader_eval.py.

  python demo/cot_probe.py --model Qwen3-0.6B --views V --system manual.txt oracle.txt --ids ids.txt --out P
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from demo.decoder import Reader  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen3-0.6B")
    ap.add_argument("--views", required=True)
    ap.add_argument("--system", nargs="+", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--think", type=int, default=400)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    keep = open(a.ids).read().split()
    views = {json.loads(x)["id"]: json.loads(x) for x in open(a.views)}
    system = "\n\n".join(open(p).read().strip() for p in a.system)
    r = Reader(a.model)
    tok, m = r.tok, r.m
    end_think = tok.encode("\n</think>\n\n", add_special_tokens=False)
    with open(a.out, "w") as f:
        for i in keep:
            v = views[i]
            t0 = time.process_time()
            msgs = [{"role": "system", "content": system}, {"role": "user", "content": v["prompt"]}]
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
            ids = tok.encode(text, add_special_tokens=False)
            with torch.no_grad():
                out = m.generate(torch.tensor([ids]), max_new_tokens=a.think, do_sample=False)
            gen = out[0, len(ids):].tolist()
            closed = "</think>" in tok.decode(gen)
            if closed:
                k = tok.decode(gen).index("</think>")
                think_text = tok.decode(gen)[:k]
            else:
                think_text = tok.decode(gen)
            full = ids + tok.encode(think_text, add_special_tokens=False) + end_think
            # score the valid answers after the (closed) think block with the shared decoder
            r.cache = None
            with torch.no_grad():
                o = m(torch.tensor([full]), use_cache=True)
            r.cache = o.past_key_values
            last = o.logits[0, -1]
            if v["answer_type"] == "action":
                res = r.choose(last, v["valid_actions"])
            elif v["answer_type"] == "index":
                res = r.choose(last, v["valid"])
            elif v["answer_type"] == "number":
                res = r.number(last)
            else:
                res = {"pred": None}
            f.write(json.dumps({"id": i, **res, "think_closed": closed, "think_tokens": len(gen),
                                "think_tail": think_text[-300:], "cpu_s": time.process_time() - t0}) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
