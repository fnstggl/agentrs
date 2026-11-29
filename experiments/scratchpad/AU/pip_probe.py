import sys, os, uuid, shutil
sys.path.insert(0, "/workspace/camlive/cam_live/src")
from cam_live.harness import sandbox as sbx
base = f"/var/tmp/cam-live-sbx-au-{uuid.uuid4().hex[:8]}"; os.makedirs(base); os.chmod(base, 0o711)
try:
    cfg = sbx.SandboxConfig(base_dir=base)
    sb = sbx.Sandbox(os.path.join(base, "ws", "t"), cfg)
    print("available", sb.available, sb.unavailable_reason)
    r = sb.run_shell("python -m pip --version; python -c 'import pip, sys; print(pip.__file__)'; echo HOME=$HOME TMP=$TMPDIR; pwd")
    print(r.exit_code, r.stdout.decode() if isinstance(r.stdout, bytes) else r.stdout, r.stderr[-2000:] if r.stderr else "")
finally:
    shutil.rmtree(base, ignore_errors=True)
