"""Source of truth for SWM3 acceptance requirements. Run once to (re)write manifest.json and, only with
--lock, manifest.lock (the frozen id set). run_checkers.py refuses to run if a locked id is missing."""
import hashlib, json, sys
from pathlib import Path
R = []
def r(id, area, title, dims="IIFE", checkers=None, note=""):
    # dims: which of Implemented/Integrated/Functional/Empirical apply
    R.append({"id": id, "area": area, "title": title,
              "dims": {"implemented": "I" in dims[:1], "integrated": dims[1:2] == "I",
                       "functional": "F" in dims, "empirical": "E" in dims},
              "checkers": checkers or {}, "note": note})
# --- examples / experience acquisition
r("EX-1", "examples", "Every eligible successful episode yields an example record or an explicit dedup association")
r("EX-2", "examples", "Acquisition is programmatic: survives L2 turn exhaustion, malformed LLM output, no LLM at all", "IIF")
r("EX-3", "examples", "Durable idempotent job queue: process death / duplicate events lose and duplicate nothing", "IIF")
r("EX-4", "examples", "Examples are grounded: every claim resolves to source transitions; unsupported claims rejected", "IIF")
r("EX-5", "examples", "Reusable experience is parameterized (no task-specific identifiers in the pattern)", "IIF")
r("EX-6", "examples", "Failed episodes with causal information yield labelled negative examples", "IIF")
r("EX-7", "examples", "Historical missed examples backfilled from real trajectories", "IF")
r("EX-8", "examples", "Lifecycle on real tasks: experience -> example -> retrieval -> use on a different task -> verified outcome")
# --- skills
r("SK-1", "skills", "Restricted capability-based skill backend executes on macOS and Linux without host exec of generated code", "IIF")
r("SK-2", "skills", "Isolated general-Python backend: Linux sandbox verified; macOS isolated or reported BLOCKED (fail closed)", "IIF")
r("SK-3", "skills", "Explicit lifecycle states with machine-readable transition reasons and evidence", "IIF")
r("SK-4", "skills", "Admission pipeline; synthetic practice alone never authorizes admission", "IIF")
r("SK-5", "skills", "Automatic skill discovery by sequence mining over successful trajectories", "IIF")
r("SK-6", "skills", "Real-benchmark lifecycle: discovered -> synthesized -> validated -> admitted -> retrieved -> executed on unseen task -> verified; survives restart")
r("SK-7", "skills", "Adversarial: file/network/unregistered-op/resource/malformed-arg/false-success all fail closed", "IIF")
r("SK-8", "skills", "No acceptance config excludes the skill kind (kinds_blocked removed)", "II")
# --- contracts / composition
r("CT-1", "contracts", "Predicate language over observable state with TRUE/FALSE/UNKNOWN; UNKNOWN never treated as TRUE", "IIF")
r("CT-2", "contracts", "Executor checks preconditions before and postconditions after execution against observations", "IIF")
r("CT-3", "contracts", "Recovery on pre/postcondition failure; no blind retry of non-idempotent operations", "IIF")
r("CT-4", "contracts", "Planner composes skills via post->pre chaining; demonstrated on a held-out task")
# --- transfer
r("NT-1", "transfer", "Diagnostic factorial P0-P11 implemented and run on paired tasks", "IIFE")
r("NT-2", "transfer", "Per-item utilization instrumentation (retrieved/presented/cited/executed, tokens, position, outcome)", "IIF")
r("NT-3", "transfer", "Ranked, evidence-backed causal explanation of absent/negative transfer delivered", "FE")
r("NT-4", "transfer", "Utilization controller on the live path: applicability, zero-selection, budget, fallback, downweighting")
r("NT-5", "transfer", "Learned SWM > fresh SWM on held-out tasks (pre-registered threshold, paired CI)", "E")
r("NT-6", "transfer", "Learned SWM > plain agent on held-out tasks (pre-registered threshold, paired CI)", "E")
r("NT-7", "transfer", "Gains reported under matched total resource budgets", "E")
# --- structural map
r("MP-1", "map", "Typed structural graph (views/resources, controls/operations, schemas, transitions) distinct from the predictor", "IIF")
r("MP-2", "map", "Built online from the agent's own observations; provenance, confidence, evidence on every entry", "IIF")
r("MP-3", "map", "State abstraction: parameterizes record ids, splits behaviourally different states", "IIF")
r("MP-4", "map", "Route planning over observed transitions; replans on unexpected transition; detects changed transitions", "IIF")
r("MP-5", "map", "Map answers where-am-I / how-to-reach / which-control / when-available / what-happens / exceptions", "IIF")
r("MP-6", "map", "Map enabled vs disabled under matched budgets: navigation success, invalid actions, steps, cost", "E")
# --- online learning
r("OL-1", "online", "Typed runtime events drive a fast (no-LLM) learner during the task", "IIF")
r("OL-2", "online", "Task-local overlay with provisional vs validated distinction; promotion only after validation", "IIF")
r("OL-3", "online", "Executor context is refreshed at decision boundaries from snapshot + overlay", "IIF")
r("OL-4", "online", "Causal demo: knowledge created mid-task changes a later action in that task; disabling it changes outcome (map, knowledge, skill)")
# --- consolidation
r("CN-1", "consolidation", "Layers E/H/A; evidence never overwritten; rollback supported", "IIF")
r("CN-2", "consolidation", "Abstraction as hypothesis test: propose, search contradictions, validate, promote/revise/reject", "IIF")
r("CN-3", "consolidation", "Contradiction and temporal versioning; exceptions represented", "IIF")
r("CN-4", "consolidation", "Regression gate before activating a replacement; prior capabilities retained", "IIF")
r("CN-5", "consolidation", "Consolidation on vs off on long streams: behavioural utility or resource efficiency", "E")
# --- predictive WM
r("WM-1", "wm", "Predictor ladder W0-W5 evaluated with frequency baseline preserved", "IIFE")
r("WM-2", "wm", "Evaluations beyond in-distribution accuracy (unseen args, context, multi-step, shift, low-data, calibration)", "IFE")
r("WM-3", "wm", "Prediction contributes to action selection, measured downstream", "IIFE")
# --- reproduction fidelity (NeoCognition public description)
r("RF-1", "fidelity", "Reproduction matrix: each publicly described capability -> our implementation -> evidence", "F")
r("RF-2", "fidelity", "Configs R0-R6 independently runnable", "IIF")
r("RF-3", "fidelity", "R2 three-component config evaluated on AutomationBench with NeoCognition's stated protocol (100 learn / 100 test)", "E")
r("RF-4", "fidelity", "World-understanding exam (facts, states, reward, reasons, software)", "IFE")
r("RF-5", "fidelity", "ServeLearnBench / OSWorld / ApprenticeBench evaluated or explicitly BLOCKED with reason", "E")
# --- science / process
r("EV-1", "eval", "Frozen splits (learn / dev / final) with leakage guard; final untouched until Stage E", "IIF")
r("EV-2", "eval", "Pre-registered thresholds and paired, cluster-aware statistics before final evaluation", "F")
r("EV-3", "eval", "Learning curve at experience checkpoints (0,1,2,5,10,20,50,100)", "E")
r("EV-4", "eval", "Retention / backward transfer / restart measured against registered tolerance", "E")
r("EV-5", "eval", "Per-subsystem ablations with harmful or ineffective mechanisms named", "E")
r("EV-6", "eval", "Cross-model transfer of one learned SWM", "E")
r("VR-1", "verification", "Checkers are mutation-tested: disabling the target capability makes its checker fail", "F")
r("VR-2", "verification", "Independent audit pass over every requirement (auditor did not implement it)", "F")
r("IN-1", "integration", "Four representations integrated through one loop with per-component contribution instrumentation", "IIF")
r("IN-2", "integration", "Full regression suite green on macOS and no regression vs baseline tag swm3-baseline-20261212", "F")
out = Path(__file__).parent
(out / "manifest.json").write_text(json.dumps({"version": 1, "requirements": R}, indent=1) + "\n")
ids = sorted(x["id"] for x in R)
if "--lock" in sys.argv:
    (out / "manifest.lock").write_text(json.dumps({"ids": ids, "sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest()}, indent=1) + "\n")
print(len(ids), "requirements")
