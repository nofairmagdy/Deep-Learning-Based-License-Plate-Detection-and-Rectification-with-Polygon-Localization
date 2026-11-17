"""Static Terraform check without provider downloads: HCL syntax, and every var./local./resource/data
reference resolves. Not a substitute for `terraform validate`. Needs `pip install python-hcl2`.

Usage: python infrastructure/scripts/static_check.py infrastructure/terraform
"""
import re, sys
from pathlib import Path
import hcl2
d = Path(sys.argv[1]); files = sorted(d.glob("*.tf"))
defs = {"var": set(), "local": set(), "res": set(), "data": set(), "out": set()}
errors = []
for f in files:
    try:
        doc = hcl2.load(open(f))
    except Exception as e:
        errors.append(f"{f.name}: PARSE ERROR {e}"); continue
    q = lambda x: x.strip('"')
    for v in doc.get("variable", []): defs["var"] |= {q(k) for k in v}
    for l in doc.get("locals", []): defs["local"] |= {q(k) for k in l}
    for r in doc.get("resource", []):
        for t, body in r.items(): defs["res"] |= {f"{q(t)}.{q(n)}" for n in body}
    for r in doc.get("data", []):
        for t, body in r.items(): defs["data"] |= {f"{q(t)}.{q(n)}" for n in body}
src = "\n".join(re.sub(r"#.*", "", f.read_text()) for f in files)
for v in sorted(set(re.findall(r"\bvar\.([a-z0-9_]+)", src)) - defs["var"]): errors.append(f"undefined var.{v}")
for v in sorted(set(re.findall(r"\blocal\.([a-z0-9_]+)", src)) - defs["local"]): errors.append(f"undefined local.{v}")
for t, n in sorted(set(re.findall(r"\b(aws_[a-z0-9_]+|random_[a-z0-9_]+)\.([a-z0-9_]+)\b", src))):
    if f"{t}.{n}" not in defs["res"] and not src.count(f'resource "{t}"') == 0 or (f"{t}.{n}" not in defs["res"] and f'resource "{t}"' in src):
        if f"{t}.{n}" not in defs["res"]: errors.append(f"undefined resource {t}.{n}")
for t, n in sorted(set(re.findall(r"\bdata\.([a-z0-9_]+)\.([a-z0-9_]+)", src)) ):
    if f"{t}.{n}" not in defs["data"]: errors.append(f"undefined data.{t}.{n}")
unused = sorted(defs["var"] - set(re.findall(r"\bvar\.([a-z0-9_]+)", src)))
print(f"{len(files)} files parsed; {len(defs['var'])} variables, {len(defs['res'])} resources, {len(defs['data'])} data sources")
print("unused variables:", unused or "none")
print("\n".join(errors) or "no unresolved references")
