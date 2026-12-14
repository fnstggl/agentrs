"""Registers the plain (no stores, no learner) executor of the SWM adapter as system "plain_cl" (copied to
src/systems/plain_cl/__init__.py of the benchmark checkout by experiments/swm3/clb/setup_vm.sh). Same prompt and
loop as "swm_cl" with an always-empty memory; it declares no baseline pass because it has no state to reset."""
from swm2.clb.system import make_system_class

from ...interface import ContinualLearningSystem, Response
from ...registry import register_system
from ...usage import UsageEvent

PlainCLSystem = register_system("plain_cl")(make_system_class(ContinualLearningSystem, Response, UsageEvent, plain=True))
