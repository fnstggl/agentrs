"""BB / live attempt 5: Ornith on the rebuilt prompts (bb_reach_prompts.py), as the live proposer runs it (its
thinking, 512 tokens, then the answer; the model card's sampling), N samples per prompt and variant; counts which
tools the calls name (browser.* / sandbox.* / discord.* / internal.*) and whether a browser call addresses the web.
GPU lock held for the measurement only.   .venv_ornith/bin/python bb_reach_gen.py PROMPTS.jsonl OUT.json [N]"""
import collections
import json
import os
import sys
import time

os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
os.environ.setdefault("HF_HUB_OFFLINE", "1")


def main(path, out, n):
    from cam_live.eval.frozen import FrozenLM, close_think, RECOMMENDED
    from cam_live.native_format import native_calls
    from cam_live.runtime.gpu_cycle import GpuLease
    rows = [json.loads(ln) for ln in open(path)]
    lease = GpuLease(hold_s=840)
    lease.acquire()
    t0 = time.time()
    res = []
    try:
        lm = FrozenLM("ornith-ai/Ornith-1.5-9B", "489cb97981b8654bcfcf30ce1f94ed1b62e07b53")
        temp, top_p, top_k = RECOMMENDED["qwen3_5"]["think"]
        for r in rows:
            p1 = lm.tok.apply_chat_template(r["messages"], tools=r["tools"], tokenize=False, add_generation_prompt=True,
                                            enable_thinking=True)
            first = lm.sample(p1, n=n, max_new=512, temperature=temp, top_p=top_p, top_k=top_k, seed=r["decision"])
            ops, web, texts = collections.Counter(), 0, []
            for i, t in enumerate(first):
                body = t.split("</think>")[0].replace("<think>", "").strip()
                ans = lm.sample(close_think(p1, body), n=1, max_new=384, temperature=temp, top_p=top_p, top_k=top_k,
                                seed=r["decision"] + 1 + i)[0]
                calls = native_calls(ans)
                for c in calls[:1]:
                    op = c["operation"]
                    ops[op.split(".")[0] + ".*" if "." in op else op] += 1
                    if op.startswith("browser.") and str((c.get("arguments") or {}).get("url", "")).startswith("http"):
                        web += 1
                texts.append({"thinking_tail": body[-400:], "answer": ans[:400]})
            res.append({"decision": r["decision"], "variant": r["variant"], "n": n, "first_call_tool_family": dict(ops),
                        "browser_web_calls": web, "prompt_tokens": lm.n_tokens(p1), "samples": texts})
            print(r["decision"], r["variant"], dict(ops), "web", web, flush=True)
    finally:
        lease.release()
    json.dump({"seconds": round(time.time() - t0, 1), "results": res}, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 6)
