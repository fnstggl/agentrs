import os, sys
os.environ["HF_HOME"] = "/workspace/.hf_home"; os.environ["HF_HUB_OFFLINE"] = "0"
from huggingface_hub import snapshot_download
SPECS = {
 "goclick": ("HongxinLi/GoClick-Base", "05633a495f9d2ce823372d0c7fd9b0b4bb67c6fa",
             ["README.md", "config.json", "configuration_florence2.py", "generation_config.json", "model.safetensors",
              "modeling_florence2.py", "preprocessor_config.json", "processing_florence2.py", "tokenizer.json",
              "tokenizer_config.json", "vocab.json"]),
 "maiui": ("Tongyi-MAI/MAI-UI-2B", "503050934809558c8dfd2ddedaf9621fa74ac2de", None),
 "vocaela": ("vocaela/Vocaela-2-500M-1024R2", "b0280f2ce8e2f126a1c3c446c70e63ee7bbeaed2", None),
}
only_small = len(sys.argv) > 2 and sys.argv[2] == "small"
for k in sys.argv[1].split(","):
    rid, rev, pats = SPECS[k]
    kw = dict(repo_id=rid, revision=rev)
    if only_small:
        kw["ignore_patterns"] = ["*.safetensors", "*.bin", "*.pt", "*.pth"]
        if pats: kw["allow_patterns"] = [p for p in pats if not p.endswith(".safetensors")]
    elif pats:
        kw["allow_patterns"] = pats
    else:
        kw["ignore_patterns"] = ["*.bin", "*.pt", "*.pth"]
    p = snapshot_download(**kw)
    print(k, p, sorted(os.listdir(p)))
