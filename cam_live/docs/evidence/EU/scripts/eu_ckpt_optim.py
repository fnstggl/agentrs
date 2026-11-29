"""EU: give an experienced checkpoint (eu_experienced.py writes it without optimizer states) the source run's optimizer
states for every parameter whose weights it did not change, so a lifetime warm start continues the source's AdamW
moments instead of restarting them at full learning rate. The consequence head the replay trained (heads.
predict_consequence.*) gets no saved state: its moments start clean (load_optimizer_state reports it 'unstepped').

usage: eu_ckpt_optim.py CKPT SOURCE_CKPT OUT_CKPT"""
import os
import shutil
import sys

import torch


def main(ck, src, out):
    from cam_live.credit.checkpoint import load_checkpoint, save_checkpoint_at
    st = load_checkpoint(ck, map_location="cpu")
    so = load_checkpoint(src, map_location="cpu")
    head = "heads.predict_consequence."
    changed = {n for n in st.weights.get("heads", {}) if n.startswith(head)}
    # every other trainable tensor must be the source's (the replay froze them): verified, not assumed
    diff = []
    for g, d in so.weights.items():
        for n, t in d.items():
            if n in changed or n.startswith(head):
                continue
            u = st.weights.get(g, {}).get(n)
            if u is not None and not torch.equal(u, t):
                diff.append(n)
    if diff:
        raise SystemExit(f"{len(diff)} tensors differ from the source besides the consequence head, e.g. {diff[:3]}")
    opts = {}
    for name, o in so.optimizers.items():
        o = dict(o)
        o["state"] = {n: s for n, s in o.get("state", {}).items() if not n.startswith(head)}
        opts[name] = o
    st.optimizers = opts
    st.extra = dict(st.extra or {})
    st.extra["optimizer_states_from"] = {"source": os.path.abspath(src), "dropped_prefix": head,
                                         "groups": sorted(opts)}
    if os.path.exists(out):
        shutil.rmtree(out)
    info = save_checkpoint_at(out, st, parent=st.extra.get("checkpoint_id", os.path.basename(ck)),
                              notes="EU: experienced checkpoint + the source run's optimizer states (consequence head "
                                    "fresh)")
    print("saved", out, {k: len(v.get("state", {})) for k, v in opts.items()}, getattr(info, "checkpoint_id", ""))


if __name__ == "__main__":
    main(*sys.argv[1:4])
