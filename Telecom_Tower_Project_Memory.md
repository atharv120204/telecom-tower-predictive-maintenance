# Telecom Tower Fault Detection: Project Memory

Everything recorded about the project from 16 to 24 November 2026, gathered from the working notes into one place.
The project folder is `Desktop\Claude\tower_faults`. The web app is branded with the Minfy Technologies logo.

---

## 1. Goal

A system that looks at photos of telecom towers and:

1. decides whether the photo shows a **telecom tower** at all (the "tower check"), then
2. classifies the tower's condition into one of **5 classes**:
   - **Clean**: no visible fault
   - **Coating peeling**: paint or zinc coating flaking off, bare metal showing
   - **Rust / corrosion**: orange-brown corrosion with scaling, pitting or streaks
   - **Fire**: flames, smoke, or fresh burn damage (including burn aftermath)
   - **Structural failure**: collapsed, bent, buckled or leaning tower
3. explains **why**, with a short sentence about the visible evidence.

**Rules set for the project**
- Power pylons and utility poles are **not** telecom towers. Close-ups of tower steel parts **do** count as towers.
- Labels come from **looking at the photo**, never from search text or file names. Uncertain photos are dropped.
- Old model versions are never overwritten; new versions are added beside them.
- A fix only counts once it has been tested on the held-out test set.

**Severity used in reports**
- **Urgent** (immediate action): fire, structural failure
- **Attention** (soon): rust, coating peeling
- **Needs manual review**: the model is less than 60% sure

---

## 2. Data

| Dataset | Size | What it is |
|---|---|---|
| `dataset4\` | 525 photos | Main fault training set (built by `build4.py` from dataset3 plus several web and Wikimedia Commons review folders). Each source folder has `labels_merged.json` and a reviewer drop list. |
| `gate_dataset\` | 998 photos | Tower check training set: 505 tower photos from dataset4 and 493 non-tower photos, including 17 power pylons (built by `build_gate.py`). |
| `user_tests\` | 139 photos | Held-out test set, never used in training: user screenshots, 9 of the user's own drone photos (all clean), and unseen web and Wikimedia photos. 64 show towers, 75 don't. `labels.csv` has file, label, tower (yes/no) and note. |
| `Desktop\Tower sample\photos` | 100 photos | Sample folder for trying deployments, with `answer_key.csv`. Its rust, peeling and most fire photos are training photos. |
| `Desktop\Rust test photos` | 18 + 9 photos | Synthetic rust test set (see section 8). |

**Labelling process:** a blind first pass by a helper agent, then a second check of every photo on contact sheets (`sheets.py`). Each class is sourced from several kinds of photo (drone, web, Commons) so the model can't learn "photo style = fault".

**Known gaps:** the test set is clean-heavy (46 clean, 11 collapse, 5 fire, 2 rust, 0 peeling), so it can't fully separate models on faults. Web coating-peeling photos are few (4), and there are no similar training photos of damaged concrete towers. About 85 later downloads are still unlabelled.

---

## 3. Model history

### v1–v3: image classifiers (early versions)
- Started with image classifiers, ending with **v3 = YOLOv8s-cls**.
- **v3 failure:** it called rusty towers, clean blue-sky towers and broken towers "fire".
  - The root cause was a **source shortcut**: web-style photos were mostly fire or collapse, while Wikimedia Commons photos were all clean. The model learned the photo source, not the fault.
  - Converting photos to greyscale still gave "fire", so colour alone wasn't the reason.
- Frozen-backbone tests (CLIP, DINOv2 and SigLIP with a linear head, `probe.py`) fixed the web photos but failed on drone close-ups (clean vs peeling is a fine texture difference).

### v4: fine-tuned SigLIP (17 Nov)
- `models\tower_fault_v4.pt`: SigLIP ViT-B/16-384, fine-tuned in two stages by `train_ft.py`. First 3 epochs train only the head, then the full model; 22 epochs, learning rate 3e-5, greyscale and hue-shift augmentation.
- Grouped 4-fold cross-validation accuracy **91.4%**; it called only 1 of 470 non-fire photos fire; web rust 92%.
- An untrained SigLIP (zero-shot) baseline scored **75.6%** on dataset4 (`zeroshot_eval.py`).

### Qwen3.5-9B vision-language model (17–18 Nov): **the model in use**
- **Base model:** Qwen3.5-9B, loaded in 4-bit at load time through Unsloth. It isn't converted on disk; the user rejected a GGUF conversion.
  - Model files: `Desktop\Claude\qwen35-9b-q4\hf-model`. Environment: `qwen35-9b-q4\tools\venv-unsloth` (torch 2.11 + CUDA 12.8, transformers 5.17, unsloth 2026.11.4, bitsandbytes 0.50.2).
  - About 6.6 GB of GPU memory after loading, 8.6 GB peak.
  - Unsloth notes that 4-bit (QLoRA) training is "not recommended" for Qwen3.5. It was used anyway because of the 12 GB GPU.
- **How it classifies** (`qwen_cls.py`): the photo is shown with a fixed question listing the 5 classes as letters A–E. The class probabilities come from the model's scores for the letters A–E in one pass, with no random sampling. Then a short reason is generated after the chosen letter.
- **Fine-tuning** (`train_qwen.py`):
  - LoRA rank 16, applied to both the vision and language layers, 2 epochs, about 1.6 seconds per image.
  - Class-balanced sampling, augmentation, and loss on the answer only.
- **Results on the same held-out photos** (fold 0, 133 photos):

| Model | Correct | Accuracy |
|---|---|---|
| Qwen + LoRA (fold 0) | 128 / 133 | **96.2%** |
| SigLIP v4 | 121 / 133 | 91.0% |
| Untrained Qwen | 118 / 133 | 88.7% |

- Untrained Qwen on all 525 photos: 83.0%.
- **Final adapter `models\qwen_lora_v1`:** trained 18 Nov on all 525 photos, 23 minutes, final loss 0.70. It got 4 of 4 on the user's examples at the time. Because v1 has seen every dataset4 photo, the accuracy shown in the app is the fold-0 held-out estimate (96.2%).

### Tower check (gate) (18 Nov)
- **Qwen gate adapter** `models\qwen_gate_v1`: a yes/no question ("Does this photo show a telecom tower?"). Probability ≥ 50% means tower.
- Gated versions were also built for the other model families, without overwriting the old ones:
  - SigLIP v5 (`models\tower_gate_siglip.pt`)
  - YOLO v4 (`models\tower_gate_yolo.pt`)
- **Gate accuracy on unseen photos:**

| Gate model | Accuracy |
|---|---|
| SigLIP | 96.1% (cross-validation) |
| Qwen | 238 / 251 (fold 0), same as SigLIP on those photos |
| Untrained Qwen | 91.2% |
| YOLO | 89.1% (cross-validation) |

- The SigLIP gate wrongly rejects the user's damaged concrete tower photo.

### Benchmark on the 139-photo test set (`meta\benchmark_139.json`)
| Version | Score |
|---|---|
| **Qwen tower check + fine-tuned (in use)** | **95%**, and rejects 75 / 75 non-tower photos |
| SigLIP v5 (gated) | 91% (rejects 68 / 75) |
| YOLO v4 (gated) | 75% |
| On the 64 tower photos only: SigLIP v4 / Qwen fine-tuned | 92% |
| Untrained SigLIP / untrained Qwen | 91% |
| YOLO v3 | 66% |

### Remaining weak spots
- Damaged **concrete** tower heads, which have no similar training photos and get called clean or rust.
- **Drone close-ups of clean steel** are often called peeling or rust (recall 0.66; YOLO v3 had 0.93 there).
- One of the user's own photos (a clean monopole next to a brown vine-covered pole, `pune_tower_north_yaw180.jpg`) fools the fault models.

---

## 4. How the system runs

```
Browser  ──►  app.py  (web server, 127.0.0.1:8765, app venv)
                │   sign-in, Sandbox, Deploy, Pipeline pages, deployment scheduler
                ▼
          qwen_worker.py  (127.0.0.1:8766, Unsloth venv, started automatically)
                │   one 4-bit Qwen3.5-9B with adapters:
                │     "gate"  -> qwen_gate_v1   (tower check)
                │     "tuned" -> active fault version (models\active.json, default qwen_lora_v1)
                │     adapter off -> untrained base (used for drawing fault boxes)
                ▼
          verdict + probabilities + reason
```

**Per photo:**
1. **Tower check:** if the tower probability is under 50%, the verdict is "No telecom tower" and the fault model isn't run.
2. **Fault model:** scores the 5 classes, and the highest one is the verdict.
3. **Reason:** a short sentence from the model, plus a standard description of the fault's typical causes.
4. A confidence below 60% is flagged as "low confidence, check manually".

Everything runs **locally**: photos are not sent anywhere. Both servers listen only on 127.0.0.1.

---

## 5. The web app

### Sign-in (20 Nov)
- **Login page:** a short description of the solution on the left, the sign-in form on the right.
- **Accounts:** stored in SQLite (`data\sandbox.db`, `auth.py`) with PBKDF2 password hashes and login history.
- The first account can only be created from the computer itself. Users are managed with `manage_users.py`.

### Sandbox page
- Upload one or more photos, by drag-and-drop or file picker.
- Each result shows:
  - the verdict, its confidence and the tower-check result
  - what the model sees
  - the typical causes
  - probability bars for all 5 classes
- **Photo viewer:** click a result photo to view it large, with arrow keys or buttons for next and previous.
- The header shows the model's status (loading, ready, or training).
- The old page that compared several models is kept as `meta\app_multi_model.py`.

### Deploy wizard (20–23 Nov)
A 5-step wizard turns the model into a running solution that watches a folder:
1. **Output format:** Excel (.xlsx), HTML report, CSV or JSON.
2. **Folders:** the folder to watch and an output folder, picked with an in-page folder browser.
3. **Schedule:** run once (default), every 15 minutes, hourly, daily, or a custom interval.
4. **Notifications:** after every check, only when problems are found, or only for urgent faults. Sent by desktop alert, email, Microsoft Teams (Adaptive Card), Slack or a generic webhook.
5. **Review**, then deploy.

**Engine** (`deploy.py`):
- **Sorting:** photos are copied (never moved) into the folders *Fire*, *Structural failure*, *Rust and corrosion*, *Coating peeling*, *Clean*, *No telecom tower* and *Needs manual review*, and a report is written to *Reports*.
- **New photos only:** the engine remembers which photos it has already checked.
- **Security:** webhook links and passwords are encrypted with Windows DPAPI.
- **Dashboard:** live progress ("Loading the model", "Checking N of M"); hovering over a result count shows up to 6 thumbnails.

**Email:**
- The user didn't want to fill in mail-server settings, so the wizard asks only for **"Send to"** and whether to attach the report.
- Mail goes through **one server-wide Gmail sender**, set up once with `set_email_sender.py` using a Gmail app password stored encrypted. This setup is **deferred until the AWS deployment**.

**Limits:**
- Deployments run only while the server is running. By the user's choice there is no auto-start with Windows.
- Real email and Teams sends haven't been tested yet.

### Pipeline page (23 Nov)
- A step-by-step diagram of how a photo is checked, the severity rules, model facts and class counts.
- **Versions table:** every trained fault version with its scores and a "Use this version" button.
- **Train a new version from the website:**
  - Pick a folder with one subfolder per verdict. A deployment's output folder already has this layout, so you can move wrongly sorted photos into the right folder and train from it.
  - "No telecom tower" and "Needs manual review" folders are skipped. At least 5 labelled photos are needed.
  - Options: include the original 525 photos (recommended), and Standard (2 passes) or Quick (1 pass).
  - While training runs, the Sandbox and deployment checks pause, because training needs the whole GPU.
  - **Output:** a new `models\qwen_lora_vN`; existing versions are never overwritten.
  - **Scoring:** the new version and the current one are compared on the 64 tower test photos plus about 20% of the user's photos held back (for classes with 5 or more photos).
  - The user then chooses whether to switch to the new version.
- **Files:** `trainer.py` (copies photos, holds out photos for scoring, pauses deployments, runs training) and `train_custom.py` (the training itself, same recipe as v1, with the user's photos counted twice).

---

## 6. Fix it, fault outlines and drawn outlines (24 Nov, trial features)

Built as a **trial** that can be removed. `revert_fixit.py` restores the previous files from `backups\before_fixit_2026-11-24`.

### "Wrong? Fix it"
- The user picks the correct verdict for a result. The photo is saved in `corrections\<verdict folder>\` and listed in `corrections\fixes.json`.
- **Instant effect:** real retraining takes about 25 minutes, so a correction can't change the model immediately. Instead, each corrected photo is remembered by an **image fingerprint** (DINOv2 ViT-B/14, on the CPU, offline):
  - A new photo that is **≥ 90% alike** (the same photo, a crop, a resize, a near-identical shot) gets the corrected verdict. This applies in the Sandbox and in deployments.
  - **75–90% alike:** the result only shows a note, "looks a bit like a photo you corrected".
  - **How the thresholds were chosen:** edited copies of a photo scored 0.81–1.0, different photos of the same tower 0.50–0.82, unrelated photos up to about 0.92.
- The result always also shows **what the model said on its own**, so it's clear the model itself hasn't changed.
- "Undo my fix" removes a correction. Photos already on the page update straight away.
- The Pipeline page has **"Train now from my fixes"**, which uses the corrections folder as the training folder.

### Fault outlines (boxes)
- For rust, peeling, fire and structural failure, yellow boxes mark where the fault is. They show on the result card and in the photo viewer, with a show/hide button.
- **Who draws the boxes:** the **untrained** base Qwen does, through its built-in ability to give box coordinates. The fine-tuned version often boxed the whole photo, because it was only taught to answer a letter. Takes about 3–6 seconds per photo.
- **Box check:** each box is cut out and scored by the fine-tuned model, and kept only if it shows the same fault. This removed boxes around intact parts, such as straight legs under a crumpled top.
- **Fallback search:** if every box is rejected, the photo is searched in a 4×4 grid of overlapping windows and the hits are merged. Takes about 11 seconds.

### Drawing the outline yourself
- "Wrong spot? Draw it" lets the user draw up to 4 boxes on the photo.
- The boxes are reused straight away for the same or near-identical photos (stored in `corrections\spots.json`).
- Each box is also cut out and saved as a training photo in the verdict folder, so the next training run learns what the fault looks like up close.
- "Remove my outline" deletes the boxes and their cut-out photos.

---

## 7. Training test: does training on new photos work? (24 Nov)

**Question:** after a correction, the model's own answer didn't change. Does the training code work?

**Method:**
1. Scored the model in use (v1) on 18 synthetic-rust photos and their 9 clean originals.
2. Trained a **throwaway test version** through the real Pipeline training code: the original 525 photos plus 15 test photos from **5 towers** (10 rusted, 5 clean originals).
3. Scored both versions on **4 other towers** that training never saw.
4. Deleted the test version afterwards. v1 stayed in use.

**Results:**

| Measure | v1 | Test version |
|---|---|---|
| 64 tower test photos | 61 / 64 | **62 / 64** (fixed a clean photo v1 called rust, broke nothing) |
| Set-aside photos from a tower that was in training | 2 / 3 | **3 / 3** (learned the light rust) |
| Rusted photos of the 4 unseen towers | **3 / 8** | 2 / 8 |
| Clean photos of the 4 unseen towers | 4 / 4 | 4 / 4 |

Training took 24.5 minutes. Peak GPU memory was 8.8 GB.

**Conclusion:** the training pipeline works and the model learns what it is shown. But 15 new photos among 525 don't generalise to towers it has never seen. For the model to really improve, it needs **dozens of varied examples** of a problem.

An earlier end-to-end test (23 Nov, 13 photos without the original 525) produced a version that scored worse (57/64 vs 61/64). This shows why the original photos should be kept in training.

---

## 8. Synthetic rust test photos

- **Folder:** `Desktop\Rust test photos`
  - `rusted\`: 18 photos, a light (~20% of the steel) and a heavy (~50%) version of each.
  - `clean originals\`: the 9 untouched photos.
  - `answer_key.csv`
  - `make_rust_photos.py`: the script that made them.
- **Source:** 9 clean tower photos from the held-out test set (2 of the user's drone photos, 7 web photos).
- **Method:**
  - The tower steel is found by marking the tower area and removing sky-coloured pixels (sampled sky colours) and vegetation.
  - Rust patches are painted on with smooth random noise, run-off streaks smeared downward, brown-orange colours, and the steel's own light, shadow and texture kept.
  - Every result was checked by eye. Leaks onto sky, leaves and antenna panels were fixed.
- v1 called 11 of 18 rusted photos rust and 8 of 9 originals clean.
- These photos are for **testing only** and should never be used for real training.

---

## 9. Engineering notes

- **Hardware:** RTX 5070 Ti Laptop GPU with 12 GB of memory. Training (about 8.6–8.8 GB) can't run alongside the photo-checking model, so checks pause while training runs.
- **Two Python environments:** the app environment (torch 2.11 + CUDA 12.8, timm, OpenCV) and the Unsloth environment for Qwen.
- **Windows issue:** replacing the training-progress file failed while the web page was reading it (PermissionError). Fixed by retrying.
- **Safety and privacy:** everything runs locally, and the servers are reachable only from this computer. Passwords are hashed; email and webhook secrets are encrypted.
- **Testing practice:** new features are tested on a separate test server with a test account, database and folders, so real data stays clean.

---

## 10. Planned / not yet done

- **AWS deployment:** planned, not started. On AWS, Windows-only parts won't carry over: DPAPI secrets, desktop alerts, opening files, and the local folder browser. Email there would suit Amazon SES or a secrets store.
- **Gmail sender setup:** deferred until after the AWS deployment.
- **Smaller fault boxes:** a plan, not built yet. The goal is to mark each rust spot separately instead of one big box:
  1. Check small tiles inside the fault area with the fine-tuned model and join the hits into small boxes (no training needed, about 15–30 seconds per photo).
  2. Optionally tighten the boxes with an orange-brown colour filter. On its own it's unreliable, because of red paint, soil and sunsets.
  3. Later, train a real spot-detection model (YOLO, already installed) once a few hundred photos with boxed rust exist. The draw-it tool could collect these.
  - The synthetic rust photos can measure this exactly, because the painted rust pixels are known.
- **More real fault data,** especially coating peeling, real rust close-ups and damaged concrete towers.
