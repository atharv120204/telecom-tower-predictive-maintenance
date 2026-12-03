# Telecom Tower Predictive Maintenance

Looks at photos of telecom towers, checks that a photo really shows a telecom tower, then sorts it into one of five conditions and explains why:

| Class | Severity |
|---|---|
| Fire | Urgent |
| Structural failure (collapsed, bent, leaning) | Urgent |
| Rust / corrosion | Attention |
| Coating peeling | Attention |
| Clean | none |

Results under 60% confidence are flagged for a manual check.

The model in use is **Qwen3.5-9B** (loaded in 4-bit with Unsloth) with two LoRA adapters: one for the tower check and one for the fault class. It scores 95% on a 139-photo held-out test set and rejects all 75 non-tower photos. Everything runs locally; both servers listen only on 127.0.0.1.

## How it runs

```
Browser ──► app.py          web app on 127.0.0.1:8765: sign-in, Sandbox, Deploy, Pipeline pages
               │
               ▼
          qwen_worker.py    model server on 127.0.0.1:8766, started by app.py
                            tower check (qwen_gate_v1) → fault class (active qwen_lora_vN) → reason
```

- **Sandbox:** upload photos and see the verdict, confidence, probability bars, the model's reason and fault outlines.
- **Deploy:** a 5-step wizard that watches a folder on a schedule, sorts photos into verdict folders, writes Excel/HTML/CSV/JSON reports and sends alerts (desktop, email, Teams, Slack, webhook).
- **Pipeline:** how a photo is checked, every trained version with its scores, and training a new version from a folder of sorted photos.
- **Fix it (trial):** correct a verdict or draw the fault outline yourself. Near-identical photos pick up the correction straight away through a DINOv2 image fingerprint.

## Version history

The commits follow the project's versions in order, dated to when each version was made (16–27 Nov 2026):

| Version | What changed |
|---|---|
| v1–v2 | YOLOv8s-cls classifiers (`train_cv.py`, `train_cv2.py`) |
| v3 | Relabelled data, YOLOv8s-cls v3 (`train_cv3.py`). It learned photo *source* instead of fault, so web photos came out as "fire" |
| Probes | Labelling rules, frozen-backbone tests with CLIP, DINOv2 and SigLIP (`probe.py`) |
| v4 | Fine-tuned SigLIP ViT-B/16 (`train_ft.py`), 91.4% in grouped cross-validation |
| Qwen | Qwen3.5-9B + LoRA (`train_qwen.py`, `qwen_cls.py`), 96.2% on held-out fold 0 |
| Gate | Tower check for every model family (`qwen_gate.py`, `build_gate.py`, `train_gate_yolo.py`), plus the 139-photo benchmark |
| Web app | Sign-in (`auth.py`), Deploy wizard (`deploy.py`), Pipeline page and training from the website (`trainer.py`, `train_custom.py`) |
| Fix it | Corrections, fault outlines and drawn outlines (`fixit.py`), as a trial |
| Redesign | New look based on Google Stitch mockups (`design/`) |
| Theme | Light/Dark button and scaling for wide screens |

`Telecom_Tower_Project_Memory.md` has the full write-up: data, every model's scores, how the app works, and what's planned next.

There was no git history while the project was being built. These commits were rebuilt afterwards from the files and the dated snapshots kept along the way (`meta/app_before_gate.py`, `meta/app_multi_model.py` and the backups taken before the Fix it, redesign and theme changes). A file that changed more than once between snapshots appears in its final form for that stage. Each commit message says where its files came from.

## Not in this repo

- **Model weights** (`models/`, about 1.3 GB). The Qwen base model is loaded from a separate folder.
- **Photos and datasets:** training sets, the held-out test photos, review folders and user corrections.
- **Local data:** accounts database, deployment state, logs and Python environments.
- **The company logo.** Put your own at `static/minfy_logo.png` (or `.svg`, `.jpg`, `.webp`).

The `design/stitch/` pages are AI-generated mockups. Text in them such as version numbers, "SOC2" or sample sign-in names is placeholder content, not a claim.

## Running it (Windows)

1. App environment: Python with torch (CUDA), timm, Pillow and openpyxl, in `venv\`.
2. Qwen environment: Unsloth, transformers and bitsandbytes, with Qwen3.5-9B and the adapters in `models\`.
3. Create the first account on the computer itself: `venv\Scripts\python.exe -I manage_users.py add <username>`
4. Start the app: `venv\Scripts\python.exe -I app.py`, then open http://127.0.0.1:8765

An NVIDIA GPU with 12 GB is enough for checking photos (about 6.6 GB) or for training (about 8.8 GB), but not both at once, so checks pause while training runs.
