"""Registers the full SWM adapter WITHOUT the runner's baseline pass as system "swm_cl_nb" (copied to
src/systems/swm_cl_nb/__init__.py of the benchmark checkout by experiments/swm3/clb/setup_vm.sh): for a stateful run
whose stateless comparison numbers already exist. Identical to "swm_cl" in every other respect."""
from swm2.clb.system import make_system_class

from ...interface import ContinualLearningSystem, Response
from ...registry import register_system
from ...usage import UsageEvent

SWMCLNoBaseline = register_system("swm_cl_nb")(
    make_system_class(ContinualLearningSystem, Response, UsageEvent, baseline=False))
