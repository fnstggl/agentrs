"""Read-only dispatcher for the evidence branch. No shell calls, network or training."""
import json,sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
BOOK=json.loads((HERE/'roadmap.json').read_text())
CARDS={q["id"]:q for q in BOOK["tickets"]}
ROLES={"C":"Environment and measurement","L":"Learner","V":"Independent verification"}
GATES=BOOK["gates"]


def check():
    assert len(CARDS)==len(BOOK["tickets"])==72
    prev=None
    guide=(HERE/'TICKETS.md').read_text()
    for key,card in CARDS.items():
        assert key==card["id"] and card["after"]==prev and card["role"] in ROLES
        assert all(card[k].strip() for k in ("entry","task","accept","fail"))
        assert guide.count("### "+key+" ")==1
        prev=key
    assert set(GATES)<=set(CARDS)
    from control_check import exhaustive,summary
    assert exhaustive()
    data=[json.loads(l) for i in range(4) for l in (HERE/f"control{i}.jsonl").read_text().splitlines()]
    assert [r["seed"] for r in data]==list(range(24,40))
    assert summary(data)==json.loads((HERE/"control_results.json").read_text())
    print("72 linked tickets, intervention twins, 64-input deployment and 16-run statistics verified")


def next_card(path):
    records=[] if path is None else [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    if len(records)>len(CARDS):raise ValueError("extra receipts")
    for key,r in zip(CARDS,records):
        if r["id"]!=key or not r["evidence"] or not r["commit"] or not r["test"]:
            raise ValueError("missing or out-of-order evidence for "+key)
        if r["status"]!="pass":
            return "HOLD "+key+"\n"+CARDS[key]["fail"]
        if key in GATES and r.get("verdict")!="pass":
            return "HOLD "+GATES[key]+"\n"+CARDS[key]["fail"]
    if len(records)==len(CARDS):return "All tickets accounted for. Review scope and claims independently."
    return card(list(CARDS)[len(records)])


def card(key):
    q=CARDS[key]
    return "\n".join([BOOK["instruction"],"",key+" | "+ROLES[q["role"]]+" | "+q["entry"],
        "Read "+BOOK["sections"][key[0]]+" in TICKETS.md.",q["task"],"Acceptance: "+q["accept"],
        "If unsuccessful: "+q["fail"],"Gate: "+GATES.get(key,"implementation only"),
        "Return the diff, exact command, evidence location, work bill, negative cases and a receipt."])


if __name__=="__main__":
    args=sys.argv[1:] or ["next"]
    if args==["check"]:check()
    elif args[0]=="next":print(next_card(args[1] if len(args)>1 else None))
    elif args[0] in CARDS:print(card(args[0]))
    else:raise SystemExit("Use check, next [receipts.jsonl], or an ID such as A04")
