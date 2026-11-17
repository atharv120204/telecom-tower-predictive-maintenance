import csv, sys, time
from pathlib import Path
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen_cls as Q
m, p = Q.load()
ids = Q.letter_ids(p)
for t in csv.DictReader(open("user_tests/labels.csv", encoding="utf-8-sig")):
    img = Image.open("user_tests/" + t["file"])
    t0 = time.time(); s = sorted(Q.score(m, p, img, ids), key=lambda x: -x[1]); t1 = time.time()
    r = Q.explain(m, p, img, Q.LETTERS[Q.CLASSES.index(s[0][0])]); t2 = time.time()
    print(f"{t['file']}: true={t['label']} -> {s[0][0]} {s[0][1]:.2f}, {s[1][0]} {s[1][1]:.2f}  [score {t1-t0:.2f}s, reason {t2-t1:.1f}s]\n   {r}", flush=True)
import torch; print("peak GB", torch.cuda.max_memory_allocated()/1e9)
