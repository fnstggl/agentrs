"""Debug plugin: record exceptions raised by os.setsid / resource.setrlimit (they run in preexec_fn children)."""
import os, resource, traceback
LOG = os.environ.get("C6A_DEBUG_LOG", "/workspace/crucible6-work/tmp-a/preexec-debug.log")
_setsid, _setrlimit = os.setsid, resource.setrlimit
def setsid():
    try:
        return _setsid()
    except BaseException as e:
        with open(LOG, "a") as fh: fh.write(f"pid {os.getpid()} setsid: {e!r}\n")
        raise
def setrlimit(which, lim):
    try:
        return _setrlimit(which, lim)
    except BaseException as e:
        with open(LOG, "a") as fh: fh.write(f"pid {os.getpid()} setrlimit({which}, {lim}) cur={resource.getrlimit(which)}: {e!r}\n")
        raise
os.setsid, resource.setrlimit = setsid, setrlimit
