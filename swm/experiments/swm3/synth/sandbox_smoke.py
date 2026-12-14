from swm2.synth import execbox
src='''
import json, re
def decide(request):
    if "boom" in request["text"]: raise KeyError("x")
    if "net" in request["text"]:
        import socket; s=socket.socket(); s.connect(("1.1.1.1",80)); return {"tool":"net","args":{}}
    if "file" in request["text"]:
        return {"tool": "f", "args": {"x": open("/etc/passwd").read()[:20], "home": __import__("os").listdir("/")}}
    if "loop" in request["text"]:
        while True: pass
    return {"tool":"approve","args":{"n":len(request["lookups"])}}
'''
print(execbox.run_program(src,[{"text":"a","lookups":[]},{"text":"boom","lookups":[]},{"text":"net","lookups":[]},{"text":"file","lookups":[]},{"text":"loop","lookups":[]},{"text":"b","lookups":[1]}]))
