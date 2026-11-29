"""CB3 diagnostic (no src change): run eval.competence with the generator in Qwen3 thinking mode, by run-time
monkeypatching of the agent built by ``competence.build_arm`` (code: an unmodified git archive of 2f55078).

What is patched, for the arm named on the command line only (``--arm-name`` ending in ``-T``):
* ``backbone.chat_prompt`` -> always ``thinking=True`` (the proposer's prompt then ends where the assistant turn
  starts; Qwen3 writes ``<think> ... </think>`` before its answer);
* ``model.generate`` -> two phases with budget forcing: (1) up to THINK_TOKENS new tokens of reasoning per sample;
  the text up to ``</think>`` is the reasoning (an unfinished one is cut there and closed); (2) the answer, generated
  from ``prompt + <think>reasoning</think>`` with the proposer's own ``max_new_tokens`` (384). Only the answer reaches
  the proposer's parser (a draft action inside the reasoning is never a candidate). The same latent, temperature and
  seed scheme as the proposer's own call;
* ``predict.candidates.action_prior_scores`` -> scores the offered candidates after sample 0's reasoning
  (``prompt + <think>reasoning</think>``): rule backbone_prior then reads the backbone's preference *after it reasoned*;
  CAM's selection rule, residuals and learning are unchanged.
Every reasoning text is appended to ``<run root>/thinking_<arm>_s<seed>.jsonl`` (one row per generate call = one
decision), with whether it finished within the budget and its token count."""
import json
import os
import sys
import time

THINK_TOKENS = int(os.environ.get("CB3_THINK_TOKENS", "768"))


def main(argv):
    from cam_live.eval import competence as C
    from cam_live.predict import candidates as K
    lease = None
    if os.environ.get("CB3_LEASE"):
        # the runtime's own lease (runtime.gpu_cycle, as a live run uses it): the shared lock is held for at most
        # CB3_HOLD_S per hold and released / re-acquired at a decision boundary in the same process (run with
        # --no-lock); the agent is built under the lease
        from cam_live.runtime import gpu_cycle, loop
        lease = gpu_cycle.GpuLease(hold_s=float(os.environ.get("CB3_HOLD_S", "840")))
        orig_start = loop.LiveRuntime.start

        def start(self, *a, **k):
            if not getattr(self, "_cb3_leased", False):
                self._cb3_leased = True
                lease.acquire()
                gpu_cycle.attach(self, lease)
            return orig_start(self, *a, **k)
        loop.LiveRuntime.start = start
        orig_build0 = C.build_arm

        def build_leased(arm, cfg, run_dir, clock):
            lease.acquire()
            return orig_build0(arm, cfg, run_dir, clock)
        C.build_arm = build_leased
    arm_name = argv[argv.index("--arm-name") + 1] if "--arm-name" in argv else ""
    root = argv[argv.index("--root") + 1]
    seed = argv[argv.index("--seed") + 1] if "--seed" in argv else "0"
    if not arm_name.endswith("-T"):
        try:
            return C.main(argv)
        finally:
            if lease is not None:
                print(json.dumps({"gpu_lease": lease.status()}), flush=True)
    log_path = os.path.join(root, f"thinking_{arm_name}_s{seed}.jsonl")
    state = {"last": None, "calls": 0}
    orig_build = C.build_arm
    orig_scores = K.action_prior_scores

    def build(arm, cfg, run_dir, clock):
        agent = orig_build(arm, cfg, run_dir, clock)
        model = agent.model
        bb = model.backbone
        orig_chat = bb.chat_prompt
        bb.chat_prompt = lambda user, system="", thinking=False: orig_chat(user, system=system, thinking=True)
        enc = bb._encode

        def generate(prompts, *, latent=None, max_new_tokens=256, temperature=0.8, num_return_sequences=1,
                     seed=None):
            t0 = time.time()
            n = max(1, int(num_return_sequences))
            first = bb.generate(list(prompts), latent=latent, max_new_tokens=THINK_TOKENS, temperature=temperature,
                                num_return_sequences=n, seed=seed)
            seconds_think = time.time() - t0
            second, thinks, finished, ntok = [], [], [], []
            for i, p in enumerate(prompts):
                for t in first[i]:
                    done = "</think>" in t
                    body = t.split("</think>")[0].replace("<think>", "").strip()
                    thinks.append(body)
                    finished.append(done)
                    ntok.append(len(enc(body)))
                    second.append(p + "<think>\n" + body + "\n</think>\n\n")
            lat2 = None if latent is None else latent.repeat_interleave(n, 0)
            ans = bb.generate(second, latent=lat2, max_new_tokens=max_new_tokens, temperature=temperature,
                              num_return_sequences=1, seed=None if seed is None else int(seed) + 1)
            out = [[ans[i * n + j][0] for j in range(n)] for i in range(len(prompts))]
            state["last"] = (prompts[0], thinks[0])
            state["calls"] += 1
            with open(log_path, "a") as f:
                f.write(json.dumps({"call": state["calls"], "ts": time.time(), "think_tokens_budget": THINK_TOKENS,
                                    "finished": finished, "think_tokens": ntok, "seconds_think": seconds_think,
                                    "seconds_total": time.time() - t0, "thinking": thinks,
                                    "answers": [a[0][:1500] for a in ans]}) + "\n")
            return out
        model.generate = generate
        return agent

    def scores(model, prompt, actions, **kw):
        last = state.get("last")
        if last is not None and prompt == last[0]:
            prompt = prompt + "<think>\n" + last[1] + "\n</think>\n\n"
        elif prompt.endswith("<|im_start|>assistant\n"):
            prompt = prompt + "<think>\n\n</think>\n\n"          # no reasoning recorded: the non-thinking format
        return orig_scores(model, prompt, actions, **kw)
    C.build_arm = build
    K.action_prior_scores = scores
    try:
        return C.main(argv)
    finally:
        if lease is not None:
            print(json.dumps({"gpu_lease": lease.status()}), flush=True)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
