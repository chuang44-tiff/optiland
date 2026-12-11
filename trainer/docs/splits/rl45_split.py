# Held-out split by patent (aliases merged) for runs 4 and 5. Owner 2026-12-11 ~17:50.
import json, os, re, sys, hashlib, shutil, collections
SRC, OUT, SEED = sys.argv[1], sys.argv[2], "rl45-20261211"
PER_CLASS = {"telephoto": 2, "retrofocus": 2, "macro": 2}   # ~10% of patents, only from the classes with many patents
al = json.load(open(os.path.join(SRC, "patent_aliases.json")))
def pid(i):
    p = re.sub(r"-ex\d+$", "", i); return al.get(p, p)
files = {}
for d in sorted(os.listdir(SRC)):
    p = os.path.join(SRC, d, d + ".jsonl")
    if os.path.isfile(p): files[d] = [l for l in open(p) if l.strip()]
by_class = collections.defaultdict(set)
for d, ls in files.items():
    for l in ls: by_class[d].add(pid(json.loads(l)["id"]))
held = set()
for c, k in PER_CLASS.items():
    ranked = sorted(by_class[c], key=lambda p: hashlib.sha256((SEED + p).encode()).hexdigest())
    held.update(ranked[:k])
for part in ("train", "heldout"):
    root = os.path.join(OUT, part); os.makedirs(root)
    for f in ("patent_aliases.json", "SCHEMA.md", "stabilise_report.json"):
        if os.path.isfile(os.path.join(SRC, f)): shutil.copy2(os.path.join(SRC, f), root)
    for d, ls in files.items():
        keep = [l for l in ls if (pid(json.loads(l)["id"]) in held) == (part == "heldout")]
        if keep:
            os.makedirs(os.path.join(root, d)); open(os.path.join(root, d, d + ".jsonl"), "w").writelines(keep)
rows = {part: sum(1 for d in os.listdir(os.path.join(OUT, part)) if os.path.isdir(os.path.join(OUT, part, d))
                  for _ in open(os.path.join(OUT, part, d, d + ".jsonl"))) for part in ("train", "heldout")}
manifest = {"source": SRC, "seed": SEED, "per_class": PER_CLASS, "heldout_patents": sorted(held),
            "rows": rows, "patents_total": len({p for s in by_class.values() for p in s})}
json.dump(manifest, open(os.path.join(OUT, "split.json"), "w"), indent=1)
print(json.dumps(manifest))
