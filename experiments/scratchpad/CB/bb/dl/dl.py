import sys
from huggingface_hub import snapshot_download
repo, rev = sys.argv[1], sys.argv[2]
p = snapshot_download(repo, revision=rev, allow_patterns=["*.json", "*.safetensors", "*.py", "*.txt", "*.model",
                                                         "*.jinja", "*.md", "LICENSE*", "tokenizer*"])
print("DONE", p, flush=True)
