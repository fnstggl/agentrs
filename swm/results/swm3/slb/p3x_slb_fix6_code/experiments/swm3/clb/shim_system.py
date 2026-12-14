"""Registers the SWM adapter with Continual Learning Bench (copied to src/systems/swm_cl/__init__.py of the
benchmark checkout on the VM by experiments/swm3/clb/setup_vm.sh). All logic is in swm2.clb.system."""
from swm2.clb.system import make_system_class

from ...interface import ContinualLearningSystem, Response
from ...registry import register_system
from ...usage import UsageEvent

SWMCLSystem = register_system("swm_cl")(make_system_class(ContinualLearningSystem, Response, UsageEvent))

