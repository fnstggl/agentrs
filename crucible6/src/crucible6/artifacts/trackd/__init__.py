"""TRACK D (MASTER_SPEC Parts 16, 18, 25): scripted, privileged, DIAGNOSTIC construction controllers.

They read the true state and hidden params, design by scratch simulation, and then build with elementary action
ids only (no state edits after setup). Their output shows that the world PERMITS construction of functional
artifacts (acceptance E3/E4/E5). It is never evidence that a learning agent invents, discovers or reuses anything.
"""
from .driver import TRACK, ScriptError, TrackDWorld  # noqa: F401
from .design import MachineDesign, MachineLayout, find_design  # noqa: F401
from .machine import evaluate_criteria, run_machine_scenario, simulator_hashes  # noqa: F401
