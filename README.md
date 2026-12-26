# AI-Powered Vehicle Detection, Tracking & Conversational Traffic Analytics

**Live App:** https://vehicle-tracking-sameeradnan.streamlit.app/

Welcome! This project turns raw road video or live camera streams into **accurate traffic counts, parking alerts, and plain-English answers**. Built as a modular end-to-end computer vision and AI system, it lets you draw road counting rules visually, watch vehicles get tracked frame by frame, and ask a conversational AI assistant questions about what happened on the road—backed strictly by saved database records rather than guesswork.

---

## 1. Objective of This Project

Manual traffic monitoring does not scale, and plain object detectors alone cannot answer operational questions like *"How many trucks crossed heading inbound?"* or *"Which cars stayed parked longer than 20 seconds?"*.

Our goal is to bridge that gap in one reliable system:

1. **See the road clearly:** Detect cars, buses, trucks, motorcycles, and bicycles in real time.
2. **Remember each vehicle:** Assign a stable tracking ID to every vehicle across frames, even during brief occlusions.
3. **Measure real traffic rules:** Count vehicles crossing a user-drawn road line in a chosen direction, detect stationary vehicles across multiple parking bays, and measure zone entries, exits, and occupancy.
4. **Store clean data:** Save every vehicle trajectory and traffic event in a lightweight relational database so analytics never require re-running heavy video inference.
5. **Talk to your traffic data:** Provide a friendly conversational AI chatbot (`Traffic AI`) powered by LangGraph and local Ollama that answers traffic questions accurately with strict numerical verification.

---

## 2. Step-by-Step Approach We Followed

Think of this system as an assembly line made of **7 clear steps**, where each step passes clean, structured data to the next:

1. **Step 1 — Video & Camera Ingestion (`src/detection/video_source.py`)**  
   We created one unified input layer (`BaseVideoSource`) that reads MP4/AVI video files, image folders, local webcams, or IP/RTSP cameras seamlessly—while automatically masking any camera passwords in logs and database records.

2. **Step 2 — Vehicle Detection (`src/detection/detector.py`)**  
   Each frame passes through **YOLO11n** (running on Apple Silicon MPS, CUDA GPU, or CPU fallback). We filter specifically for vehicle classes (`car`, `bus`, `truck`, `motorcycle`, `bicycle`) so non-traffic clutter does not pollute downstream tracking.

3. **Step 3 — Multi-Object Tracking (`src/tracking/bytetrack.py`)**  
   To prevent counting the same car 30 times per second, we implemented **ByteTrack** from scratch using an 8-state Kalman Filter (to predict motion) and two-stage Hungarian IoU matching (to keep track IDs consistent even when vehicles briefly hide behind another car).

4. **Step 4 — Interactive Scene Setup (`app.py`, `src/components/counting_line_canvas/`)**  
   Before processing a full video, users see the first frame right away, inspect live preview detections, and draw their **counting line (`A → B`)**, **crossing direction**, and **multiple rectangular parking zones** directly on the image using normalized `(0–1)` coordinates so rules work across any video resolution.

5. **Step 5 — Traffic Rule Analytics (`src/counting/`, `src/parking/`, `src/entry_exit/`)**  
   - **Line Crossing:** Uses 2D segment intersection and cross-product side checks to count only the selected direction while preventing duplicate counts for the same Track ID.
   - **Multi-Zone Parking:** Tracks dwell time and movement radius independently for every `(zone_name, track_id)` pair (`moving` → `temporarily_stopped` → `potentially_parked`).
   - **Entry / Exit:** Uses monitored-region polygon containment with hysteresis debouncing to avoid flickering counts at border edges.

6. **Step 6 — Fast Database Persistence (`src/database/`)**  
   Every processed run stores session configuration, vehicle histories, counting events, parking events, and entry/exit logs in **SQLite (WAL mode)** via SQLAlchemy 2.x using 30-frame batched writes for smooth speed.

7. **Step 7 — Grounded Conversational Chatbot (`src/chatbot/`)**  
   A **LangGraph ReAct agent** equips the chatbot with 7 read-only tools (counting metrics, parking status, zone flows, vehicle summaries, session listing/switching, and guarded read-only SQL). When Ollama (`qwen3.5:4b`) formats a friendly reply, our metric-grounding guard verifies every number against SQLite—and falls back deterministically if Ollama is offline or mismatched.

---

## 3. Tools & Tech Stack Used

| Layer | Tools Used | Why We Chose Them |
|---|---|---|
| **Object Detection** | `YOLO11n` (`ultralytics`), `PyTorch` | Fast single-stage detector with crisp accuracy and Apple MPS / GPU acceleration. |
| **Multi-Object Tracking** | Custom `ByteTracker` (`NumPy`, `SciPy`) | Recovers low-confidence occluded detections without heavy deep Re-ID overhead. |
| **Video & Visuals** | `OpenCV`, `FFmpeg`, `Pillow` | Reliable frame reading, bounding-box/HUD annotation, and fast web-playable H.264 MP4 output (`faststart`). |
| **Database & Schema** | `SQLite` (WAL), `SQLAlchemy 2.x`, `Pydantic` | Zero-setup relational storage with ACID safety, fast batched inserts, and strict read-only query isolation. |
| **Conversational AI** | `LangGraph`, `LangChain Core`, `Ollama` (`qwen3.5:4b`) | Explicit tool-calling orchestration + local LLM phrasing + deterministic offline fallback. |
| **User Interface** | `Streamlit`, Custom HTML5 Canvas | Rapid interactive command center (`Road Setup`, `Traffic Summary`, `Vehicle Logs`) with draggable road rules and floating `Traffic AI` orb. |
| **Testing & Benchmarks** | `pytest`, `pytest-mock`, `UA-DETRAC` | Automated verification across CV, tracking, SQL security, chatbot grounding, and Streamlit UI flows. |

---

## 4. Visual Output & Verified Results

![Sample Annotated UA-DETRAC Frame](outputs/session_15_frame_0075.jpg)

All numbers below come directly from running the real pipeline and evaluation scripts in this repository:

- **Detection Quality (`UA-DETRAC MVI_20011`, 200 frames, MPS, IoU = 0.50):**  
  Precision **89.98%** · Recall **82.03%** · F1 **85.82%** · Mean IoU **84.00%** · Detector Speed **44.64 FPS**
- **Tracking Quality (`ByteTracker` on `MVI_20011`, 200 frames):**  
  MOTA **73.16%** · IDF1 **81.44%** · ID Switches **9**
- **End-to-End 4K Pipeline Throughput (910 frames, `2160×3840 @ 30 FPS`):**  
  Optimized from **5.9 FPS (`154.42s`)** up to **27.39 FPS (`33.23s`)** with bit-exact counting and analytics results.
- **Automated Test Suite:**  
  **108 / 108 tests passing** (`pytest -v`), covering CV mapping, tracking recovery, directional counting, multi-zone parking, SQL injection/authorizer guards, metric grounding, video delivery, and Streamlit UI theme & interactions.

---

## 5. Quick Start (Run Locally)

1. **Install dependencies (Python 3.11+ recommended):**
   ```bash
   pip install -r requirements.txt
   ```
2. **Optional environment config:**
   ```bash
   cp .env.example .env
   ```
3. **Optional local LLM setup (chatbot still works deterministically without it):**
   ```bash
   ollama pull qwen3.5:4b
   ollama serve
   ```
4. **Download sample UA-DETRAC traffic clip & launch the dashboard:**
   ```bash
   python3 data/prepare_ua_detrac.py --sequence detrac_1_MVI_20011 --max-frames 200
   streamlit run app.py
   ```

### Useful Commands

```bash
# Run CLI pipeline directly on a video
python3 -m src.pipeline --video data/sample_ua_detrac/detrac_1_MVI_20011/MVI_20011.mp4 --direction a_to_b

# Run separated detection + tracking benchmark on UA-DETRAC
python3 -m src.evaluation.benchmark

# Run offline tests (107 tests) or full test suite including live Ollama (108 tests)
python3 -m pytest -v -m "not live_ollama"
python3 -m pytest -v
```

---

## 6. Repository Structure

```text
AI-Powered/
├── app.py                              # Streamlit Command Center + Traffic AI Chatbot UI
├── src/
│   ├── pipeline.py                     # End-to-end processing orchestrator
│   ├── config.py                       # App settings & normalized scene ROI config
│   ├── schemas.py                      # Shared dataclasses across modules
│   ├── detection/                      # YOLO11n detector, class mapper, video/camera sources, overlays
│   ├── tracking/                       # Custom ByteTrack Kalman + 2-stage Hungarian tracker
│   ├── counting/                       # Directional virtual line counter & deduplication
│   ├── parking/                        # Multi-zone parking ROI & dwell-time state machine
│   ├── entry_exit/                     # Monitored-zone entry/exit & occupancy tracking
│   ├── database/                       # SQLAlchemy ORM, WAL setup & batched writer
│   ├── analytics/                      # Deterministic DB query metrics
│   ├── chatbot/                        # LangGraph agent, 7 tools, grounding & SQL security guards
│   ├── components/                     # Custom HTML5 counting/parking canvas & live camera stream
│   └── evaluation/                     # UA-DETRAC loader & separated detection/tracking benchmark
├── data/
│   ├── README.md                       # UA-DETRAC dataset guide
│   └── prepare_ua_detrac.py            # Range-request sample downloader & MP4 builder
├── outputs/
│   ├── evaluation_report.json          # Saved benchmark report
│   └── session_15_frame_0075.jpg       # Annotated sample output image
├── pre_implementation_research/
│   └── research_references.md          # Literature notes & technical decision records
├── tests/                              # 108 automated unit, security, UI & pipeline tests
├── FINAL_PROJECT_REPORT.md             # Deep 20-section engineering report
└── requirements.txt
```

---

## 7. Current Limitations

- **COCO Vehicle Labels:** Standard COCO `yolo11n.pt` distinguishes `car`, `bus`, `truck`, `motorcycle`, and `bicycle` (grouping vans under `car`/`truck` unless custom UA-DETRAC weights are enabled via `CLASS_MAPPING_MODE=detrac`).
- **Visual-Only Parking Detection:** Stationary dwell detection cannot tell whether an engine is off or whether a spot permits parking.
- **Far-Field Vehicles:** Very small distant vehicles on elevated highway cameras account for most missed detections (`82.03%` raw recall at `conf=0.30`).
- **Cloud Hardware Limits:** On Streamlit Community Cloud (CPU-only), inference runs slower than Apple Silicon MPS or local GPU; live local hardware webcams require running locally (`streamlit run app.py`) or streaming via an accessible IP/RTSP URL.

For deeper mathematical formulas, database schemas, and architecture trade-offs, see [FINAL_PROJECT_REPORT.md](FINAL_PROJECT_REPORT.md) and [pre_implementation_research/research_references.md](pre_implementation_research/research_references.md).
