"""Strict validation of R2 records against the versioned JSON schemas (own minimal validator; jsonschema not required).
Supports: const, enum, type (incl. list), pattern, minimum/maximum, minItems/maxItems, required, additionalProperties=false."""
import json, os, re

_SCH = {}
def schema(name):
    if name not in _SCH:
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "schemas", name + ".schema.json")
        _SCH[name] = json.load(open(p))
    return _SCH[name]

def _ty(v, t):
    m = {"string": str, "object": dict, "array": list}
    if t == "integer": return isinstance(v, int) and not isinstance(v, bool)
    if t == "number": return isinstance(v, (int, float)) and not isinstance(v, bool)
    if t == "null": return v is None
    if t == "boolean": return isinstance(v, bool)
    return isinstance(v, m[t])

def errors(rec, sch):
    out = []
    if not isinstance(rec, dict): return ["not an object"]
    props = sch["properties"]
    for k in rec:
        if k not in props: out.append("unknown field %s" % k)
    for k in sch.get("required", []):
        if k not in rec: out.append("missing %s" % k)
    for k, v in rec.items():
        p = props.get(k)
        if p is None: continue
        if "const" in p and v != p["const"]: out.append("%s const" % k)
        if "enum" in p and v not in p["enum"]: out.append("%s enum" % k)
        if "type" in p:
            ts = p["type"] if isinstance(p["type"], list) else [p["type"]]
            if not any(_ty(v, t) for t in ts): out.append("%s type" % k); continue
        if v is None: continue
        if "pattern" in p and isinstance(v, str) and not re.search(p["pattern"], v): out.append("%s pattern" % k)
        if "minimum" in p and isinstance(v, (int, float)) and v < p["minimum"]: out.append("%s minimum" % k)
        if "maximum" in p and isinstance(v, (int, float)) and v > p["maximum"]: out.append("%s maximum" % k)
        if isinstance(v, list):
            if "minItems" in p and len(v) < p["minItems"]: out.append("%s minItems" % k)
            if "maxItems" in p and len(v) > p["maxItems"]: out.append("%s maxItems" % k)
            it = p.get("items")
            if it:
                for x in v:
                    if "enum" in it and x not in it["enum"]: out.append("%s item enum" % k); break
                    if "type" in it and not _ty(x, it["type"]): out.append("%s item type" % k); break
    return out

def validate_observation(rec):
    e = errors(rec, schema("Observation"))
    if not e:
        if rec["availability_time_ns"] < rec["event_time_ns"]: e.append("availability < event")
        u = rec.get("uncertainty_upper_ns")
        if u is not None and u < rec["availability_time_ns"]: e.append("uncertainty_upper < availability")
        if rec["kind"] == "packet" and rec.get("src") is None and rec.get("proto") is not None: e.append("packet proto without src")
    return e
