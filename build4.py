"""Build dataset4 = dataset3 + newly labeled photos (web3, web4, cm3) that passed both the blind
labeling pass and my own visual check. Writes class folders and dataset_index.csv.
Run: venv\\Scripts\\python.exe -I build4.py"""
import csv, json, shutil
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parent
OUT = BASE / "dataset4"
MAP = {"clean": "clean", "fire": "fire", "rust_corrosion": "rust_corrosion",
       "structural_failure": "structural_failure", "coating_peeling": "coating_peeling"}
SOURCES = [("web3_review", "web"), ("web4_review", "web"), ("web5_review", "web"), ("cm3_review", "commons")]

rows = list(csv.DictReader(open(BASE / "dataset3" / "dataset_index.csv", encoding="utf-8-sig")))
print("dataset3:", len(rows))
for folder, domain in SOURCES:
    d = BASE / folder
    if not (d / "labels_merged.json").exists():
        print("skip", folder, "(not labeled yet)")
        continue
    labels = json.load(open(d / "labels_merged.json", encoding="utf-8"))
    rev = json.load(open(d / "my_review.json", encoding="utf-8")) if (d / "my_review.json").exists() else {}
    drop, after = set(rev.get("drop", [])), set(rev.get("aftermath", []))
    relabel = rev.get("relabel", {})
    group_of = {}
    for gi, ids in enumerate(rev.get("same_incident", [])):
        for i in ids:
            group_of[i] = f"{folder}_inc{gi}"
    n = 0
    for x in labels:
        lab = relabel.get(x["id"], x["label"])
        if lab not in MAP or x["id"] in drop:
            continue
        sub = "aftermath" if x["id"] in after else (x.get("subtype") or lab)
        rows.append({"id": x["id"], "path": str(d / f"{x['id']}.jpg"), "label": MAP[lab], "subtype": sub,
                     "group": group_of.get(x["id"], x["id"]), "domain": domain, "view": x.get("view", ""),
                     "sky": x.get("sky", ""), "reason": x.get("reason", "")})
        n += 1
    print(folder, "added", n)

if OUT.exists():
    shutil.rmtree(OUT)
for r in rows:
    (OUT / r["label"]).mkdir(parents=True, exist_ok=True)
    shutil.copy(r["path"], OUT / r["label"] / f"{r['id']}.jpg")
with open(OUT / "dataset_index.csv", "w", newline="", encoding="utf-8-sig") as fh:
    w = csv.DictWriter(fh, fieldnames=["id", "path", "label", "subtype", "group", "domain", "view", "sky", "reason"])
    w.writeheader(); w.writerows(rows)
c = Counter((r["domain"], r["label"]) for r in rows)
labs = sorted({r["label"] for r in rows})
print("total", len(rows))
print("domain".ljust(9), *[l[:12].ljust(13) for l in labs])
for dom in sorted({r["domain"] for r in rows}):
    print(dom.ljust(9), *[str(c[(dom, l)]).ljust(13) for l in labs])
