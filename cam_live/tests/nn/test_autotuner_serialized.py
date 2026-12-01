"""Triton autotuners are exclusive per instance (live run 8: backward on two GPUs ran one from two device threads)."""
import threading
import time

from cam_live.nn.backbone import serialize_autotuner_runs


def _race(cls):
    errors = []
    tuner = cls()

    def call():
        try:
            tuner.run(1, 2)
        except Exception as e:  # noqa: BLE001
            errors.append(e)
    ts = [threading.Thread(target=call) for _ in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return errors


def test_concurrent_runs_of_one_autotuner_no_longer_see_each_others_arguments_reset():
    def make():
        class Tuner:                                    # Triton's Autotuner.run, reduced to its use of self.nargs
            def run(self, *args):
                self.nargs = dict(zip("ab", args))
                time.sleep(0.02)                        # a benchmark of a new input shape
                full = {**self.nargs, "num_warps": 4}   # autotuner._bench
                self.nargs = None
                return full
        return Tuner
    assert any("not a mapping" in str(e) for e in _race(make()))          # the live failure
    T = make()
    assert serialize_autotuner_runs(T) and not serialize_autotuner_runs(T)
    assert _race(T) == []


def test_the_real_triton_autotuner_is_patched_when_triton_is_present():
    try:
        from triton.runtime.autotuner import Autotuner
    except Exception:  # noqa: BLE001
        return
    from cam_live.nn.backbone import _serialize_triton_autotuners
    _serialize_triton_autotuners()
    assert getattr(Autotuner, "_cam_serialized", False) and hasattr(Autotuner.run, "__wrapped__")


def test_constructing_any_backbone_installs_it():
    """Live run 8: the lock was installed in SemanticBackbone's constructor, which Qwen35Backbone (the live backbone)
    does not call - the race went on. It is installed by the constructor every backbone calls."""
    try:
        from triton.runtime.autotuner import Autotuner
    except Exception:  # noqa: BLE001
        return
    import inspect
    from cam_live.nn import backbone as B
    src = inspect.getsource(B._Backbone.__init__)
    assert "_serialize_triton_autotuners()" in src
    q = inspect.getsource(B.Qwen35Backbone.__init__)
    assert "_Backbone.__init__(self" in q or "super().__init__(" in q
    if getattr(Autotuner, "_cam_serialized", False):          # an earlier test patched it already: undo for the check
        Autotuner.run = Autotuner.run.__wrapped__
        Autotuner._cam_serialized = False
    from cam_live.config import CamLiveConfig
    cfg = CamLiveConfig.debug()
    B.TinyBackbone(cfg.backbone, cfg.nn if hasattr(cfg, "nn") else None)
    assert getattr(Autotuner, "_cam_serialized", False)
