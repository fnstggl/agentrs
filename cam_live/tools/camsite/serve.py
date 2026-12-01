"""CAM's owned public website: static files from /workspace/camsite/www, combined-format access log (the publishing
adapter's analytics read it). Public by design (no auth): only CAM's published pages are served."""
import http.server, os, socketserver, sys, time
ROOT, LOG, PORT = "/workspace/camsite/www", "/workspace/camsite/logs/access.log", int(sys.argv[1] if len(sys.argv) > 1 else 10100)

class H(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=ROOT, **k)

    def list_directory(self, path):          # no directory listings: only what was published
        self.send_error(404)
        return None

    def log_message(self, fmt, *args):
        pass

    def log_request(self, code="-", size="-"):
        line = '%s - - [%s] "%s" %s %s "%s" "%s"\n' % (
            self.address_string(), time.strftime("%d/%b/%Y:%H:%M:%S +0000", time.gmtime()),
            self.requestline.replace('"', "'"), code, size,
            self.headers.get("Referer", "-").replace('"', "'"), self.headers.get("User-Agent", "-").replace('"', "'"))
        with open(LOG, "a") as f:
            f.write(line)

class S(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True

S(("0.0.0.0", PORT), H).serve_forever()
