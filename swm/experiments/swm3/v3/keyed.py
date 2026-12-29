"""Chance keyed by the life (R000084/F133). Inside ``with Keyed(ids, N, seed)`` every draw whose first dimension is the batch is made for all N lives in a fixed order and the lives of the batch take theirs: neighbours in the batch change
nothing. The number of the draw is part of the key, so the work must be the same for everybody (fixed stages and moves)."""
import torch
from torch.overrides import TorchFunctionMode


class Keyed(TorchFunctionMode):
    def __init__(self, ids, N, seed):
        super().__init__()
        self.ids, self.N, self.seed, self.calls = torch.as_tensor(ids, device="cuda"), N, seed, 0

    def fresh(self):
        self.calls += 1
        return torch.Generator("cuda").manual_seed(self.seed * 1000003 + self.calls)

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        if kwargs.get("generator") is None or func not in (torch.rand, torch.randn, torch.randint, torch.multinomial):
            return func(*args, **kwargs)
        B = len(self.ids)
        if func is torch.multinomial:
            w, n = args[0], args[1] if len(args) > 1 else kwargs["num_samples"]
            if w.ndim != 2 or len(w) != B:
                return func(*args, **kwargs)
            assert kwargs.get("replacement"), "drawn without replacement: not keyed"
            u = torch.rand(self.N, n, device="cuda", generator=self.fresh(), dtype=torch.double)[self.ids]
            c = w.double().cumsum(1)
            return torch.searchsorted(c, u * c[:, -1:], right=True).clamp(max=w.shape[1] - 1)
        size = args[-1] if isinstance(args[-1], (tuple, list, torch.Size)) else args[(1 if func is torch.randint else 0):]
        size = tuple(int(s) for s in size)
        if not size or size[0] != B:
            return func(*args, **kwargs)
        kwargs["generator"] = self.fresh()
        head = args[:-1] if func is torch.randint else ()
        return func(*head, (self.N, *size[1:]), **kwargs)[self.ids]
