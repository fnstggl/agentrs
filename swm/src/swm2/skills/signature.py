"""Typed signatures and the tool JSON schema, generated from annotations (diagnosis §4.0 rule 5, defect P2).

v1 typed skill parameters by substring search in a free-text description, so ``list[str]`` became ``"string"`` and
an agent following the schema sent one Google Ads operation per character; ``bool`` became ``"string"`` and
``"false"`` was truthy (agent.py:130-162). Here the type comes from the parameter's annotation, parsed as an AST,
the schema is generated from it, defaults are honoured (a parameter with a default is not required), and arguments
are validated and coerced against the schema before a skill runs ("the schema is the interface", hermit
author-tool/SKILL.md; Apache-2.0).

Annotation -> schema follows SkillWeaver's ``_schemify_annotation`` (knowledge_base/generate_schema.py:7-38, MIT),
re-implemented: ints are "integer" (not "number"), ``Optional[T]`` / ``T | None`` / ``None`` defaults allow null,
``dict`` is an object. See NOTICE.

For skills imported from v1 (no annotations in the code), ``signature_from_source(..., param_docs=...)`` reads the
type expression that v1's learner wrote at the head of each parameter description (``"list[str]: emails to add"``,
``"str or None: tag name"``); only a strict type grammar is accepted, anything else is ``"any"`` and flagged.
"""
from __future__ import annotations

import ast
import dataclasses
import json
import re
from typing import Any, Iterable

SCALARS = {"str": {"type": "string"}, "int": {"type": "integer"}, "float": {"type": "number"},
           "bool": {"type": "boolean"}, "dict": {"type": "object"}, "list": {"type": "array"},
           "Any": {}, "any": {}, "object": {}, "None": {"type": "null"}}


class SignatureError(ValueError):
    pass


@dataclasses.dataclass
class Param:
    name: str
    annotation: str               # source text of the type ("" = unannotated)
    schema: dict[str, Any]
    required: bool
    default: Any = None
    has_default: bool = False
    doc: str = ""


@dataclasses.dataclass
class Signature:
    name: str
    params: list[Param]
    returns: str = ""
    typed_from: str = "annotations"      # "annotations" | "v1-param-docs"
    untyped: list[str] = dataclasses.field(default_factory=list)   # params whose type is unknown

    def json_schema(self) -> dict[str, Any]:
        props = {}
        for p in self.params:
            s = dict(p.schema)
            if p.doc:
                s["description"] = p.doc[:300]
            if p.has_default and _json_ok(p.default):
                s["default"] = p.default
            props[p.name] = s
        return {"type": "object", "properties": props, "required": [p.name for p in self.params if p.required],
                "additionalProperties": False}

    def render(self, omit: Iterable[str] = ()) -> str:
        parts = []
        omit = set(omit)
        for p in self.params:
            if p.name in omit:
                continue
            t = f": {p.annotation}" if p.annotation else ""
            d = f" = {p.default!r}" if p.has_default else ""
            parts.append(f"{p.name}{t}{d}")
        r = f" -> {self.returns}" if self.returns else ""
        return f"{self.name}({', '.join(parts)}){r}"

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Signature":
        d = dict(d)
        d["params"] = [Param(**p) for p in d.get("params") or []]
        return cls(**d)


def _json_ok(x: Any) -> bool:
    try:
        json.dumps(x)
        return True
    except (TypeError, ValueError):
        return False


# ----------------------------------------------------------------------------------------------- annotation -> schema
def schema_of(node: ast.expr | None) -> dict[str, Any]:
    """JSON schema of an annotation AST node. Raises SignatureError on anything outside the type grammar."""
    if node is None:
        raise SignatureError("missing annotation")
    if isinstance(node, ast.Constant) and node.value is None:
        return {"type": "null"}
    if isinstance(node, ast.Constant) and isinstance(node.value, str):     # string annotation "list[str]"
        return schema_of(_parse_type(node.value))
    if isinstance(node, ast.Name):
        if node.id in SCALARS:
            return dict(SCALARS[node.id])
        raise SignatureError(f"unsupported type {node.id!r}")
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "typing":
        return schema_of(ast.Name(id=node.attr))
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):      # T | None
        return _union([schema_of(node.left), schema_of(node.right)])
    if isinstance(node, ast.Subscript) and isinstance(node.value, (ast.Name, ast.Attribute)):
        head = node.value.id if isinstance(node.value, ast.Name) else node.value.attr
        args = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
        h = head.lower()
        if h in ("list", "sequence", "set", "tuple"):
            if h == "tuple" and len(args) != 1 and not (len(args) == 2 and isinstance(args[1], ast.Constant)
                                                        and args[1].value is Ellipsis):
                return {"type": "array", "prefixItems": [schema_of(a) for a in args]}
            return {"type": "array", "items": schema_of(args[0])}
        if h in ("dict", "mapping"):
            out: dict[str, Any] = {"type": "object"}
            if len(args) == 2:
                out["additionalProperties"] = schema_of(args[1])
            return out
        if h == "optional":
            return _union([schema_of(args[0]), {"type": "null"}])
        if h == "union":
            return _union([schema_of(a) for a in args])
        if h == "literal":
            vals = [a.value for a in args if isinstance(a, ast.Constant)]
            if len(vals) != len(args):
                raise SignatureError("Literal[...] takes constants only")
            return {"enum": vals}
    raise SignatureError(f"unsupported annotation {ast.unparse(node)!r}")


def _union(schemas: list[dict[str, Any]]) -> dict[str, Any]:
    flat: list[dict[str, Any]] = []
    for s in schemas:
        for x in (s["anyOf"] if "anyOf" in s else [s]):
            if set(x) == {"type"} and isinstance(x["type"], list):
                flat.extend({"type": t} for t in x["type"])
            else:
                flat.append(x)
    uniq = []
    for s in flat:
        if s not in uniq:
            uniq.append(s)
    if all(set(s) == {"type"} for s in uniq):
        return {"type": [s["type"] for s in uniq]} if len(uniq) > 1 else uniq[0]
    return {"anyOf": uniq}


def _parse_type(text: str) -> ast.expr:
    t = text.strip()
    t = re.sub(r"\s+or\s+", " | ", t)          # v1 docs write "str or None"
    try:
        return ast.parse(t, mode="eval").body
    except SyntaxError as e:
        raise SignatureError(f"not a type expression: {text!r}") from e


_V1_TYPE_HEAD = re.compile(r"^\s*([A-Za-z_][\w\[\], |.]*?(?:\s+or\s+[A-Za-z_][\w\[\], |.]*?)*)\s*:\s")


def type_from_v1_doc(doc: str) -> tuple[str, dict[str, Any]] | None:
    """('list[str]', schema) from a v1 parameter description 'list[str]: ...', or None."""
    m = _V1_TYPE_HEAD.match(doc or "")
    if not m:
        return None
    text = m.group(1).strip()
    try:
        return text, schema_of(_parse_type(text))
    except SignatureError:
        return None


# ----------------------------------------------------------------------------------------------- source -> signature
def _function(code: str, name: str | None = None) -> ast.FunctionDef:
    tree = ast.parse(code)
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if name:
        fns = [f for f in fns if f.name == name]
    if len(fns) != 1:
        raise SignatureError("expected exactly one top-level function")
    return fns[0]


def signature_from_source(code: str, name: str | None = None, *, param_docs: dict[str, str] | None = None,
                          require_annotations: bool = True) -> Signature:
    """Typed signature of the skill function. With ``param_docs`` (v1 import), unannotated parameters take the type
    written at the head of their description. ``require_annotations`` raises on an untyped parameter."""
    fn = _function(code, name)
    a = fn.args
    if a.vararg or a.kwarg or a.posonlyargs:
        raise SignatureError("*args, **kwargs and positional-only parameters are not allowed in a skill signature")
    positional = list(a.args)
    defaults: list[ast.expr | None] = [None] * (len(positional) - len(a.defaults)) + list(a.defaults)
    allp = list(zip(positional, defaults)) + list(zip(a.kwonlyargs, a.kw_defaults))
    params: list[Param] = []
    untyped: list[str] = []
    typed_from = "annotations"
    docs = param_docs or {}
    for arg, dflt in allp:
        has_default = dflt is not None
        default = None
        if has_default:
            try:
                default = ast.literal_eval(dflt)
            except ValueError as e:
                raise SignatureError(f"default of {arg.arg!r} must be a literal") from e
        ann = ""
        doc = docs.get(arg.arg, "")
        if arg.annotation is not None:
            ann = ast.unparse(arg.annotation)
            schema = schema_of(arg.annotation)
        else:
            got = type_from_v1_doc(doc) if doc else None
            if got:
                ann, schema = got
                typed_from = "v1-param-docs"
                doc = doc.split(":", 1)[1].strip() if ":" in doc else doc
            else:
                if require_annotations:
                    raise SignatureError(f"parameter {arg.arg!r} has no type annotation")
                schema = {}
                untyped.append(arg.arg)
        if has_default and default is None:
            schema = _union([schema, {"type": "null"}]) if schema else schema
        params.append(Param(arg.arg, ann, schema, required=not has_default, default=default,
                            has_default=has_default, doc=doc))
    returns = ast.unparse(fn.returns) if fn.returns is not None else ""
    return Signature(fn.name, params, returns, typed_from, untyped)


# ----------------------------------------------------------------------------------------------- argument checking
class ArgumentError(ValueError):
    pass


def _types(schema: dict[str, Any]) -> list[str]:
    t = schema.get("type")
    if t is None:
        return []
    return list(t) if isinstance(t, list) else [t]


def _coerce(value: Any, schema: dict[str, Any], where: str) -> Any:
    if not schema:
        return value
    if "enum" in schema:
        if value not in schema["enum"]:
            raise ArgumentError(f"{where}: {value!r} not one of {schema['enum']}")
        return value
    if "anyOf" in schema:
        errs = []
        for s in schema["anyOf"]:
            try:
                return _coerce(value, s, where)
            except ArgumentError as e:
                errs.append(str(e))
        raise ArgumentError(f"{where}: no alternative matched ({'; '.join(errs)})")
    types = _types(schema)
    if not types:
        return value
    if value is None:
        if "null" in types:
            return None
        raise ArgumentError(f"{where}: null not allowed")
    errs = []
    for t in [x for x in types if x != "null"]:
        try:
            return _coerce_one(value, t, schema, where)
        except ArgumentError as e:
            errs.append(str(e))
    raise ArgumentError("; ".join(errs))


def _coerce_one(value: Any, t: str, schema: dict[str, Any], where: str) -> Any:
    if t == "string":
        if isinstance(value, str):
            return value
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return str(value)
        raise ArgumentError(f"{where}: expected a string, got {type(value).__name__}")
    if t == "boolean":
        if isinstance(value, bool):
            return value
        if isinstance(value, str) and value.strip().lower() in ("true", "false"):
            return value.strip().lower() == "true"            # "false" is False (P2), never truthy
        if isinstance(value, int) and value in (0, 1):
            return bool(value)
        raise ArgumentError(f"{where}: expected a boolean, got {value!r}")
    if t == "integer":
        if isinstance(value, bool):
            raise ArgumentError(f"{where}: expected an integer, got a boolean")
        if isinstance(value, int):
            return value
        if isinstance(value, float) and value.is_integer():
            return int(value)
        if isinstance(value, str) and re.fullmatch(r"\s*-?\d+\s*", value):
            return int(value)
        raise ArgumentError(f"{where}: expected an integer, got {value!r}")
    if t == "number":
        if isinstance(value, bool):
            raise ArgumentError(f"{where}: expected a number, got a boolean")
        if isinstance(value, (int, float)):
            return value
        if isinstance(value, str):
            try:
                return float(value)
            except ValueError:
                pass
        raise ArgumentError(f"{where}: expected a number, got {value!r}")
    if t == "array":
        if isinstance(value, str):
            s = value.strip()
            if s.startswith("["):                               # a JSON-encoded list is accepted ...
                try:
                    value = json.loads(s)
                except ValueError as e:
                    raise ArgumentError(f"{where}: expected an array, got an unparsable string") from e
            else:                                               # ... a bare string never is (no per-char split)
                raise ArgumentError(f"{where}: expected an array, got a string")
        if not isinstance(value, (list, tuple)):
            raise ArgumentError(f"{where}: expected an array, got {type(value).__name__}")
        items = schema.get("items") or {}
        return [_coerce(v, items, f"{where}[{i}]") for i, v in enumerate(value)]
    if t == "object":
        if isinstance(value, str) and value.strip().startswith("{"):
            try:
                value = json.loads(value)
            except ValueError as e:
                raise ArgumentError(f"{where}: expected an object") from e
        if not isinstance(value, dict):
            raise ArgumentError(f"{where}: expected an object, got {type(value).__name__}")
        ap = schema.get("additionalProperties")
        if isinstance(ap, dict):
            return {k: _coerce(v, ap, f"{where}.{k}") for k, v in value.items()}
        return value
    if t == "null":
        if value is None:
            return None
        raise ArgumentError(f"{where}: expected null")
    raise ArgumentError(f"{where}: unknown schema type {t!r}")


def coerce_args(sig: Signature | dict[str, Any], args: dict[str, Any]) -> dict[str, Any]:
    """Validate ``args`` against the signature: unknown names and missing required parameters are errors, defaults
    are filled in, values are checked and safely coerced ("80" -> 80 for an int, "false" -> False for a bool; a bare
    string for a list is refused)."""
    if isinstance(sig, dict):
        sig = Signature.from_dict(sig)
    if not isinstance(args, dict):
        raise ArgumentError("arguments must be a JSON object")
    names = {p.name for p in sig.params}
    unknown = sorted(set(args) - names)
    if unknown:
        raise ArgumentError(f"unknown argument(s) {unknown}; parameters are {sorted(names)}")
    out: dict[str, Any] = {}
    for p in sig.params:
        if p.name in args:
            out[p.name] = _coerce(args[p.name], p.schema, p.name)
        elif p.required:
            raise ArgumentError(f"missing required argument {p.name!r}")
        else:
            out[p.name] = p.default
    return out


__all__ = ["Param", "Signature", "SignatureError", "ArgumentError", "schema_of", "type_from_v1_doc",
           "signature_from_source", "coerce_args"]
