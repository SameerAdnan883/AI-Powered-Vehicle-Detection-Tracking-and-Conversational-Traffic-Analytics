# UA-DETRAC Dataset Documentation & Preparation Guide

## 1. Dataset Overview

**UA-DETRAC** (University at Albany DEtection and TRACking; Wen et al., *CVIU* 2020) is a real-world multi-object vehicle detection and tracking benchmark recorded from elevated road overpasses across 100 traffic sequences.

| Property | Specification |
|---|---|
| **Total Sequences** | 100 sequences (60 training, 40 testing) |
| **Total Frames** | > 140,000 frames (~1.21M bounding boxes) |
| **Frame Resolution** | $960 \times 540$ pixels (RGB JPEG) |
| **Frame Rate** | 25 FPS |
| **Conditions** | Sunny, Cloudy, Night, Rainy; Static and Unstable cameras |
| **Official Categories** | `car`, `bus`, `van`, `others` (trucks/tankers grouped under `others`) |

---

## 2. Dataset Availability Audit (Verified During Setup)

1. **Assignment URL (`https://www.kaggle.com/datasets/bratjay/ua-detrac-orig`):** Returned `HTTP 404` during environment inspection, and no Kaggle API credentials (`~/.kaggle/kaggle.json`) are present on this machine.
2. **Original Lab Mirror (`https://detrac-db.rit.albany.edu/Data/...`):** Redirects to the CNSE lab page (archive retired).
3. **Active Public Mirror Used (`https://huggingface.co/datasets/abhineet123/ua_detrac`):** Verified live over HTTPS with HTTP `Accept-Ranges: bytes` support:
   - `ua_detrac_training_set.zip` (5.63 GB, 60 sequences: `detrac_1_MVI_20011` .. `detrac_60_MVI_63563`)
   - `ua_detrac_test_set.zip` (4.25 GB, 40 sequences)
   - Also available on Kaggle via community mirrors such as `bharathkrishnak/ua-detrac`.

### Critical Annotation Format Differences

Our pipeline supports **both** official UA-DETRAC sequence XML and the live Hugging Face `abhineet123/ua_detrac` CSV/Pascal-VOC format:

1. **Official UA-DETRAC Sequence XML (`DETRAC-Train-Annotations-XML/<seq>.xml`):**
   ```xml
   <sequence name="MVI_20011">
     <sequence_attribute camera_state="unstable" sence_weather="sunny"/>
     <ignored_region>
       <box left="778.75" top="24.75" width="181.75" height="63.5"/>
     </ignored_region>
     <frame num="1">
       <target_list>
         <target id="1">
           <box left="592.75" top="378.8" width="160.05" height="160.2"/>
           <attribute occlusion="0" truncation_ratio="0" vehicle_type="car"/>
         </target>
       </target_list>
     </frame>
   </sequence>
   ```
   - Provides per-frame `target id`, `box` (`left, top, width, height`), and `vehicle_type` (`car`, `bus`, `van`, `others`).

2. **Hugging Face `abhineet123/ua_detrac` (`annotations.csv`):**
   - Columns: `,filename,width,height,class,xmin,ymin,xmax,ymax,confidence,target_id`
   - Preserves exact $960 \times 540$ JPEG frames, persistent `target_id` tracking identities (`1, 2, 3...`), and `ignored` region rows (`target_id = -1`).
   - **Important limitation observed directly:** In this repackaged mirror, `class` was collapsed to a generic `vehicle` label rather than preserving `car`/`bus`/`van`/`others`. Therefore, evaluation against this mirror validates **class-agnostic vehicle detection (Precision/Recall/F1/AP@0.5)** and **multi-object tracking (MOTA/IDF1/IDSW)**, while category-specific classification (`car`, `bus`, `truck`) is validated separately on COCO-labeled samples / unit tests and documented transparently.

---

## 3. Expected Directory Structure

Full or sample UA-DETRAC files are stored under `data/` and **excluded from Git** via `.gitignore`:

```text
data/
├── README.md                  # Tracked in Git
├── prepare_ua_detrac.py       # Tracked in Git (reproducible download & MP4 builder)
├── sample_ua_detrac/          # Gitignored extracted sample (e.g., MVI_20011)
│   └── detrac_1_MVI_20011/
│       ├── image000001.jpg ...
│       ├── annotations.csv
│       └── MVI_20011.mp4      # 25 FPS assembled sequence video
└── raw/                       # Gitignored full dataset if downloaded locally
```

---

## 4. Reproducible Download & Preparation Commands

### Option A — Download a Real UA-DETRAC Sample Sequence (Recommended, ~25 MB)

Uses HTTP Range requests directly against `abhineet123/ua_detrac` to extract `detrac_1_MVI_20011` (first 250 frames = 10 seconds at 25 FPS, plus full `annotations.csv`) and builds `MVI_20011.mp4`:

```bash
python3 data/prepare_ua_detrac.py --sequence detrac_1_MVI_20011 --max-frames 250
```

### Option B — Full Dataset via Kaggle CLI (Requires `~/.kaggle/kaggle.json`)

```bash
pip install kaggle
kaggle datasets download -d bharathkrishnak/ua-detrac -p data/raw --unzip
```

### Option C — Full Dataset via Hugging Face CLI

```bash
pip install huggingface_hub
hf download abhineet123/ua_detrac ua_detrac_training_set.zip --repo-type dataset --local-dir data/raw
unzip data/raw/ua_detrac_training_set.zip -d data/raw/train
```

---

## 5. Sample Processing Command

Once `data/sample_ua_detrac/detrac_1_MVI_20011/MVI_20011.mp4` is prepared:

```bash
python3 -m src.pipeline --video data/sample_ua_detrac/detrac_1_MVI_20011/MVI_20011.mp4
```
