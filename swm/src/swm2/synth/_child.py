"""Runs INSIDE the sandbox: stdin = {"source": <program>, "requests": [...]}; stdout = one JSON list with, per
request, {"out": <what decide returned>} or {"err": <one line>}. Each call has its own alarm."""
import json
import signal
import sys
import traceback


class _Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise _Timeout()


def main():
    job = json.load(sys.stdin)
    res = []
    env = {"__name__": "policy"}
    try:
        exec(compile(job["source"], "policy.py", "exec"), env)
        decide = env["decide"]
    except BaseException as e:  # noqa: BLE001
        msg = "program does not load: " + "".join(traceback.format_exception_only(type(e), e)).strip()[:300]
        json.dump([{"err": msg} for _ in job["requests"]], sys.stdout)
        return
    signal.signal(signal.SIGALRM, _alarm)
    for req in job["requests"]:
        try:
            signal.setitimer(signal.ITIMER_REAL, float(job.get("per_call_s", 1.0)))
            out = decide(json.loads(json.dumps(req)))
            signal.setitimer(signal.ITIMER_REAL, 0)
            json.dumps(out)
            res.append({"out": out})
        except _Timeout:
            res.append({"err": "timeout"})
        except BaseException as e:  # noqa: BLE001
            signal.setitimer(signal.ITIMER_REAL, 0)
            tb = traceback.extract_tb(e.__traceback__)
            line = next((f.lineno for f in reversed(tb) if f.filename == "policy.py"), None)
            res.append({"err": f"{type(e).__name__}: {str(e)[:160]} (policy.py line {line})"})
    json.dump(res, sys.stdout)


main()
