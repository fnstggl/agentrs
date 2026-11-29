import sys, os, uuid, shutil
sys.path.insert(0, "/workspace/camlive/cam_live/src")
from cam_live.harness import sandbox as sbx
base = f"/var/tmp/cam-live-sbx-au-{uuid.uuid4().hex[:8]}"; os.makedirs(base); os.chmod(base, 0o711)
try:
    sb = sbx.Sandbox(os.path.join(base, "ws", "t"), sbx.SandboxConfig(base_dir=base))
    r = sb.run_shell("python -c 'import sys; print(sys.path)'; python - <<'PY'\nimport importlib.metadata as m\nfor d in m.distributions():\n    try:\n        v = d.metadata['Version']\n    except Exception as e:\n        v = repr(e)\n    if not v: print('BAD', d._path)\nPY")
    print(r.exit_code, r.stdout[-3000:], r.stderr[-3000:])
finally:
    shutil.rmtree(base, ignore_errors=True)
