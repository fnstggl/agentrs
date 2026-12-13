"""Tiny local CRM website used to exercise SkillWeaver's browser loop without WebArena."""
from flask import Flask, request, redirect
app = Flask(__name__)
C = {
 "ada-lovelace": dict(name="Ada Lovelace", email="ada@analytical.io", company="Analytical Engines Ltd", tags=["lead"], owner="unassigned"),
 "grace-hopper": dict(name="Grace Hopper", email="grace@navy.mil", company="US Navy", tags=[], owner="unassigned"),
 "alan-turing": dict(name="Alan Turing", email="alan@bletchley.uk", company="Bletchley Park", tags=["customer"], owner="sam"),
}
D = {"engine-upgrade": dict(name="Engine upgrade", contact="ada-lovelace", stage="Prospect", value=12000),
     "compiler-license": dict(name="Compiler license", contact="grace-hopper", stage="Negotiation", value=8000)}
OWNERS = ["unassigned", "jordan", "sam", "alex"]; STAGES = ["Prospect", "Negotiation", "Won", "Lost"]
def page(title, body):
    return f"""<!doctype html><html><head><title>{title} - Acme CRM</title></head><body>
<nav><a href="/">Home</a> | <a href="/contacts">Contacts</a> | <a href="/deals">Deals</a></nav><main><h1>{title}</h1>{body}</main></body></html>"""
@app.get("/")
def home(): return page("Dashboard", f"<p>{len(C)} contacts, {len(D)} open deals.</p>")
@app.get("/contacts")
def contacts():
    q = request.args.get("q", "").lower()
    rows = "".join(f'<tr><td><a href="/contacts/{k}">{v["name"]}</a></td><td>{v["company"]}</td><td>{v["owner"]}</td></tr>' for k, v in C.items() if q in v["name"].lower())
    return page("Contacts", f'<form method="get" action="/contacts"><label>Search contacts <input name="q" type="search" value="{q}"></label><button>Search</button></form>'
                f'<table><thead><tr><th>Name</th><th>Company</th><th>Owner</th></tr></thead><tbody>{rows}</tbody></table>')
@app.get("/contacts/<k>")
def contact(k):
    v = C[k]; opts = "".join(f'<option {"selected" if o==v["owner"] else ""}>{o}</option>' for o in OWNERS)
    return page(v["name"], f'<p>Email: {v["email"]}</p><p>Company: {v["company"]}</p><p>Owner: {v["owner"]}</p>'
      f'<ul aria-label="Tags">{"".join(f"<li>{t}</li>" for t in v["tags"])}</ul>'
      f'<form method="post" action="/contacts/{k}/tag"><label>New tag <input name="tag"></label><button>Add tag</button></form>'
      f'<form method="post" action="/contacts/{k}/owner"><label>Owner <select name="owner">{opts}</select></label><button>Assign owner</button></form>')
@app.post("/contacts/<k>/tag")
def tag(k): C[k]["tags"].append(request.form["tag"]); return redirect(f"/contacts/{k}")
@app.post("/contacts/<k>/owner")
def owner(k): C[k]["owner"] = request.form["owner"]; return redirect(f"/contacts/{k}")
@app.get("/deals")
def deals():
    rows = "".join(f'<tr><td><a href="/deals/{k}">{v["name"]}</a></td><td>{C[v["contact"]]["name"]}</td><td>{v["stage"]}</td><td>${v["value"]}</td></tr>' for k, v in D.items())
    return page("Deals", f'<table><thead><tr><th>Deal</th><th>Contact</th><th>Stage</th><th>Value</th></tr></thead><tbody>{rows}</tbody></table>')
@app.get("/deals/<k>")
def deal(k):
    v = D[k]; opts = "".join(f'<option {"selected" if s==v["stage"] else ""}>{s}</option>' for s in STAGES)
    return page(v["name"], f'<p>Contact: {C[v["contact"]]["name"]}</p><p>Stage: {v["stage"]}</p><form method="post" action="/deals/{k}/stage"><label>Stage <select name="stage">{opts}</select></label><button>Update stage</button></form>')
@app.post("/deals/<k>/stage")
def stage(k): D[k]["stage"] = request.form["stage"]; return redirect(f"/deals/{k}")
@app.get("/state.json")
def state(): return {"contacts": C, "deals": D}
if __name__ == "__main__": app.run(port=5055)
