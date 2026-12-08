# minimal read-only stand-in for pydantic.BaseModel (scratch audit shim; defaults + model_copy/model_dump only)
import copy
class BaseModel:
    def __init__(self, **kw):
        for k, v in type(self).__dict__.items():
            pass
        ann = {}
        for c in reversed(type(self).__mro__):
            ann.update(getattr(c, "__annotations__", {}))
        for k in ann:
            setattr(self, k, copy.deepcopy(getattr(type(self), k)) if hasattr(type(self), k) else None)
        for k, v in kw.items():
            setattr(self, k, v)
        self._fields = list(ann)
    def model_copy(self, update=None):
        n = copy.copy(self)
        for k, v in (update or {}).items():
            setattr(n, k, v)
        return n
    def model_dump(self, exclude=None):
        return {k: getattr(self, k) for k in self._fields if not exclude or k not in exclude}
def field_validator(*a, **k):
    return lambda f: f
def model_validator(*a, **k):
    return lambda f: f
