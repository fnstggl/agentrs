"""CLR: CAM continual-learning research package (standalone; imports nothing from cam_live/agentrs/crucible)."""
from .core import (BOUNDARIES, ORACLE, TASK_FREE, BaseLearner, Learner, RunConfig, RunResult, Setting, Stream, Task,
                   run_stream, save_result)

__all__ = ["BOUNDARIES", "ORACLE", "TASK_FREE", "BaseLearner", "Learner", "RunConfig", "RunResult", "Setting",
           "Stream", "Task", "run_stream", "save_result"]
