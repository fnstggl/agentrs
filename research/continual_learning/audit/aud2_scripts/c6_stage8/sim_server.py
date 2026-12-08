"""Simulator role WITHOUT the jail: crucible6.iso.host.serve over an inherited L-channel fd; control = JSON lines on
stdin/stdout. usage: sim_server.py L_FD STORE_DIR   (run with the C6 copy on PYTHONPATH)"""
import json, sys
from crucible6.iso import host

class Ctl:
    def __init__(self):
        self.out = sys.stdout
        sys.stdout = sys.stderr            # keep library prints off the control pipe
    def send(self, obj):
        self.out.write(json.dumps(obj, default=str) + "\n"); self.out.flush()
    def recv(self):
        line = sys.stdin.readline()
        return json.loads(line) if line else None

host.serve(Ctl(), l_fds=[int(sys.argv[1])], e_fd=-1, store=sys.argv[2])
