"""Build gate_dataset: tower vs no_tower, for the "is there a telecom tower?" check.
tower    = dataset4 photos (telecom/radio/TV towers, masts, rooftop antennas, close-ups of tower steel parts)
no_tower = power pylons / utility poles (user rule: pylons are NOT telecom towers) + visually checked
           no-tower photos (neg_review downloads + earlier rejects). Ambiguous steel close-ups were dropped.
Run: venv\\Scripts\\python.exe -I build_gate.py"""
import csv, json, shutil
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parent
OUT = BASE / "gate_dataset"
dec = json.loads((BASE / "meta" / "gate_decisions.json").read_text())
pylons, unclear = set(dec["pylon_negatives"]), set(dec["exclude_unclear"])

# dropped after my contact-sheet check: tower visible, or steel close-ups that could be tower parts
DROP_NEG = set("""neg_061 neg_150 neg_160 neg_189 neg_223 neg_246 neg_359 neg_367
web3_161 web3_567 web3_327 web3_470 web3_448 web3_072 web3_111 web3_401 web3_340 web3_154 web3_207 web3_381
web3_483 web3_162 web3_341 web5_008 web5_019 web5_022 web4_055 web4_069 web4_125 web4_123 web4_091 web3_283
cm3_018 cm3_121 cm3_123 cm3_125 cm3_066 cm3_116 cm3_010 cm3_076 cm3_090 cm3_016 cm3_087 cm3_002""".split())
SAME = [["cm3_017", "cm3_081", "cm3_014", "cm3_056", "cm3_092", "cm3_022", "cm3_089"]]  # one sculpture, many photos
group_of = {i: f"same{n}" for n, g in enumerate(SAME) for i in g}

rows = []
for r in csv.DictReader(open(BASE / "dataset4" / "dataset_index.csv", encoding="utf-8-sig")):
    if r["id"] in unclear:
        continue
    lab = "no_tower" if r["id"] in pylons else "tower"
    rows.append({"id": r["id"], "path": r["path"], "label": lab, "subtype": "pylon" if lab == "no_tower" else r["label"],
                 "group": r["group"], "domain": r["domain"]})
for p in sorted((BASE / "neg_review").glob("neg_*.jpg")):
    if p.stem not in DROP_NEG:
        rows.append({"id": p.stem, "path": str(p), "label": "no_tower", "subtype": "scene", "group": p.stem, "domain": "web"})
for x in json.loads((BASE / "meta" / "neg_harvest_candidates.json").read_text(encoding="utf-8")):
    if x["id"] not in DROP_NEG:
        rows.append({"id": x["id"], "path": str(BASE / x["path"]), "label": "no_tower", "subtype": "reject_scene",
                     "group": group_of.get(x["id"], x["id"]), "domain": "commons" if x["id"].startswith("cm") else "web"})

if OUT.exists():
    shutil.rmtree(OUT)
for r in rows:
    (OUT / r["label"]).mkdir(parents=True, exist_ok=True)
    shutil.copy(r["path"], OUT / r["label"] / f"{r['id']}.jpg")
with open(OUT / "dataset_index.csv", "w", newline="", encoding="utf-8-sig") as fh:
    w = csv.DictWriter(fh, fieldnames=["id", "path", "label", "subtype", "group", "domain", "reason"])
    w.writeheader()
    for r in rows:
        w.writerow({**r, "reason": ""})
print(len(rows), Counter(r["label"] for r in rows), Counter(r["subtype"] for r in rows if r["label"] == "no_tower"))
