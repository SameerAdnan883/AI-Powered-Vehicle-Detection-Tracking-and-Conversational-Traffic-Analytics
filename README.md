# AI-Powered Vehicle Detection, Tracking & Conversational Traffic Analytics System

**Live Demo**:- https://vehicle-tracking-sameeradnan.streamlit.app/

**Vehicle Intelligence Command Center** — an end-to-end computer vision, multi-object tracking, directional traffic analytics, relational persistence, live camera monitoring, and grounded conversational AI system built for traffic surveillance videos (evaluated on **UA-DETRAC**).

---

## Key Features

- **Scene Setup & Interactive Multi-Zone Canvas (`app.py`, `src/components/counting_line_canvas/`):** Tab 1 extracts and caches the first valid video frame (preserving aspect ratio, resolution, and FPS) and overlays live YOLO11n detections (`Scene Setup` confidence slider updates preview immediately without reprocessing video). Directly on the image, users can:
  - **Draw, move, and resize the virtual counting line** (`Draw Line`, `Move Line`, draggable `A`/`B` markers, `Reset Line`, `Diagonal Preset`) with `epoch` + `event_id` state persistence preventing Streamlit rerun snapback.
  - **Create, resize (8 corner/edge handles), move, select, rename, and delete multiple independent parking zones** (`Zone 1`, `Zone 2`, …) in normalized `[0.0, 1.0]` coordinates with distinct per-zone boundary colors inside a collapsible **PARKING ZONE EDITOR** expander.
  - Configure detector and temporal parameters inside a collapsed-by-default **DETECTOR & TEMPORAL PROCESSING PARAMETERS** expander and stream live annotated video frames directly into the preview container when **Confirm Configuration & Process Full Video** is pressed.
- **Single-Direction Counting (`src/counting/line_counter.py`):** Configurable **SELECT COUNTING DIRECTION** (`Direction A -> B`, `Direction B -> A`, or `Both Directions`). Opposite-direction vehicles remain detected and tracked, while the primary counting metric counts only the selected direction (tracking opposite crossings separately in session metadata).
- **Video Mode & Live Camera Mode (`src/detection/video_source.py`, `src/pipeline.py`):** Unified `BaseVideoSource` abstraction supporting **Video Mode** (`FileVideoSource` for MP4/AVI/image sequences) and **Live Camera Mode** (`LocalCameraSource` via OpenCV device index, and `IPCameraSource` for HTTP/MJPEG/RTSP streams with credential masking and automatic reconnection).
- **Vehicle Detection & Documented Class Mapping (`src/detection/`):** Ultralytics `yolo11n.pt` inference (Apple MPS / CUDA / CPU) with model caching, MPS warm-up, COCO vehicle pre-filtering (`[1, 2, 3, 5, 7]`), explicit COCO-to-system category mapping (`car`, `bus`, `truck`, `motorcycle`, `bicycle`), and optional UA-DETRAC custom label-space mode (`car`, `bus`, `van`, `others`).
- **ByteTrack Multi-Object Tracking (`src/tracking/`):** Pure NumPy/SciPy 8-state Kalman Filter + two-stage Hungarian IoU association (`high_thresh` + `low_thresh` occlusion recovery + lost-track buffer).
- **Multi-Zone Parking & Entry/Exit Analytics (`src/parking/`, `src/entry_exit/`):** Independent per-`(zone_name, track_id)` dwell tracking (`moving`, `temporarily_stopped`, `potentially_parked`, `exited_region`) with duplicate `potentially_parked` suppression per zone and debounced monitored-region entry/exit/occupancy tracking.
- **Normalized SQLite Persistence & Batched Writes (`src/database/`):** SQLAlchemy 2.x schema in WAL mode storing session configs (`counting_line_norm`, `selected_direction`, `parking_zones_norm`, confidence, parking threshold) alongside 30-frame batched transactional persistence (`_BatchedFrameWriter`) and an async `avc1` `VideoWriter`.
- **Deterministic Analytics & Grounded Chatbot (`src/analytics/`, `src/chatbot/`):** Local Ollama (`qwen3.5:4b`) synthesis grounded strictly in parameterized SQLite queries with clause-level metric validation (`validate_metric_claims`), lexical SQL pre-validation + SQLite `mode=ro` / `PRAGMA query_only=ON` / `set_authorizer` guardrails, and deterministic fallback.

---

## Architecture Overview

```text
   [Video File / Image Dir]        [Local Webcam]         [IP Camera (HTTP/MJPEG/RTSP)]
              │                          │                              │
              └──────────────────────────┼──────────────────────────────┘
                                         ▼
                        [BaseVideoSource Abstraction]
                                         │
                                         ▼
              [VehicleDetector (YOLO11n + ClassMapper)] ──► [Scene Setup Interactive Canvas]
                                         │                   (Line A/B + Multi-Zone Parking ROIs)
                                         ▼
                     [ByteTracker (Kalman + 2-Stage IoU)]
                                         │
          ┌──────────────────────────────┼──────────────────────────────┐
          ▼                              ▼                              ▼
[VirtualLineCounter]            [ParkingDetector]              [EntryExitMonitor]
(Selected Direction Filter)     (Per-Zone ROI + Dwell)         (Polygon Hysteresis)
          └──────────────────────────────┼──────────────────────────────┘
                                         ▼
            [TrafficRepository -> SQLite WAL (30-frame batched commits)]
                                         │
          ┌──────────────────────────────┴──────────────────────────────┐
          ▼                                                             ▼
[TrafficAnalyticsService]                              [Async avc1 MP4 + 720px UI Preview]
          │
          ▼
[TrafficChatbot (Intent Router + Metric Grounding Guard + Ollama qwen3.5:4b)]
```

---

## Repository Structure

```text
AI-Powered/
├── pre_implementation_research/
│   └── research_references.md      # Literature review & Technical Decision Records
├── data/
│   ├── README.md                   # UA-DETRAC documentation & download guide
│   └── prepare_ua_detrac.py        # Range-request sample extractor & MP4 builder
├── src/
│   ├── config.py                   # Environment Settings & SceneAnalyticsConfig ROIs
│   ├── schemas.py                  # Shared dataclasses across CV, tracking, analytics
│   ├── pipeline.py                 # Unified TrafficPipeline (process_source & process_video)
│   ├── components/
│   │   └── counting_line_canvas/   # Custom HTML5 Canvas component (line & multi-zone editor)
│   ├── detection/                  # YOLO11n detector, class mapper, video_io, video_source, visualizer
│   ├── tracking/                   # ByteTrack Kalman + two-stage Hungarian tracker
│   ├── counting/                   # Directional virtual line crossing & deduplication
│   ├── parking/                    # Multi-zone ROI + dwell-time parking state machine
│   ├── entry_exit/                 # Monitored zone entry/exit & occupancy tracking
│   ├── database/                   # SQLAlchemy models, WAL setup, repository & batched writer
│   ├── analytics/                  # Deterministic DB-backed analytics metrics
│   ├── chatbot/                    # Intent router, grounding guard, SQL guard, Ollama engine
│   └── evaluation/                 # UA-DETRAC XML/CSV loader & separated benchmark
├── tests/                          # 89 tests across 15 suites (CV, tracking, UI, SQL, grounding, perf)
├── outputs/                        # evaluation_report.json & small Session 1 sample snapshots
├── app.py                          # Vehicle Intelligence Command Center (Streamlit entry point)
├── backgroun_image.jpeg            # Application starry-night full-screen background asset
├── pytest.ini                      # Pytest markers (live_ollama, local_camera)
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── FINAL_PROJECT_REPORT.md
└── FINAL_AUDIT_REPORT.md
```

---

## Installation & Configuration

1. **Verify Python 3.11+ and install dependencies:**
   ```bash
   python3 --version
   pip install -r requirements.txt
   ```
   *(Linux / headless deployment note: if deploying on a container without `libGL`, install system `libgl1` + `libglib2.0-0` or use `opencv-python-headless`.)*
2. **Configure environment variables (optional):**
   ```bash
   cp .env.example .env
   ```
3. **Ensure Ollama is running locally with `qwen3.5:4b` (optional — deterministic fallback works offline):**
   ```bash
   ollama pull qwen3.5:4b
   ollama serve
   ```
4. **Download real UA-DETRAC sample sequence (`MVI_20011`, 200 frames):**
   ```bash
   python3 data/prepare_ua_detrac.py --sequence detrac_1_MVI_20011 --max-frames 200
   ```
   See [data/README.md](data/README.md) for full-dataset instructions.

---

## Running the Application

### 1. Launch the Streamlit Dashboard
```bash
streamlit run app.py
```

#### Workflow A — Video Mode & Interactive Scene Setup
1. In the sidebar, keep **Operating Mode = VIDEO MODE** and choose a local video path (default `data/sample_ua_detrac/detrac_1_MVI_20011/MVI_20011.mp4`) or upload an MP4/AVI/MOV.
2. On **1. Scene Setup**, inspect the cached first-frame preview showing resolution, FPS, and live detections.
3. Choose **Draw Line** or **Move Line** to draw/drag the virtual counting line directly on the image or reposition `A`/`B` endpoints, then pick **SELECT COUNTING DIRECTION** (`Direction A -> B` or `Direction B -> A`).
4. Expand **PARKING ZONE EDITOR**, switch canvas mode to **Parking Zones**, and click-and-drag on the video preview to create rectangular zones (`Zone 1`, `Zone 2`, …). Drag corner/edge handles to resize, drag interiors to move, or rename/select/delete individual zones.
5. Expand **DETECTOR & TEMPORAL PROCESSING PARAMETERS** to tune confidence threshold (`0.15–0.85`), parking stationary duration, parking stationary radius, or max frames.
6. Click **Confirm Configuration & Process Full Video** to watch live annotated frames stream in place, then explore **2. Analytics Overview**, **3. Tracks & Events**, and **4. Conversational Chatbot** (or reload historical sessions from the sidebar without reprocessing video).

#### Workflow B — Live Camera Mode
1. Switch sidebar **Operating Mode** to **LIVE CAMERA MODE** and pick **Local Camera** (macOS camera permission required) or **IP Webcam** (`http://.../video` or `rtsp://...`; embedded credentials are masked via `sanitize_stream_url()` and never stored in SQLite).
2. Click **Test Connection**, configure the counting line/zones, and click **Start Live Monitoring** (and **Stop Live Monitoring** to release camera handles and finalize DB persistence cleanly).

### 2. Run Video Processing via CLI
```bash
python3 -m src.pipeline --video data/sample_ua_detrac/detrac_1_MVI_20011/MVI_20011.mp4 --direction a_to_b
```

### 3. Run Separated UA-DETRAC Benchmark & Chatbot Audit
```bash
python3 -m src.evaluation.benchmark
```

### 4. Run Tests
```bash
# Offline suite (88 tests; excludes live_ollama; runs local camera check if hardware attached)
python3 -m pytest -v -m "not live_ollama"

# Full test suite (89 tests: unit, UI, multi-zone parking, performance, SQL security, grounding, live Ollama)
python3 -m pytest -v
```

---

## Sample Outputs & Verified Metrics

- Evaluation JSON: [outputs/evaluation_report.json](outputs/evaluation_report.json)
- Sample annotated UA-DETRAC snapshot: [outputs/session_15_frame_0075.jpg](outputs/session_15_frame_0075.jpg)
- UA-DETRAC `MVI_20011` (200 frames, `mps`): Raw Detection Precision **0.8998**, Recall **0.8203**, F1 **0.8582**, Mean IoU **0.8400** (`44.64 FPS` in `evaluation_report.json`, accelerated to **`47.98 FPS`** after optimization); ByteTrack Tracking MOTA **0.7316**, IDF1 **0.8144**, IDSW **9**.
- 910-frame 4K (`2160×3840 @ 30 FPS`) pipeline throughput: improved from **`5.9 FPS` (`154.42s`)** to **`27.39 FPS` (`33.23s`)** on identical Session 7 configuration with bit-exact analytics (`50` unique vehicles, `6` passed, `34` entries, `9` exits).

---

## Known Limitations

- **COCO Lack of `van` Class:** Standard COCO-pretrained `yolo11n.pt` detects `car`, `bus`, `truck`, `motorcycle`, and `bicycle`, grouping vans under `car`/`truck`. `vans_passed` reports `0` unless custom UA-DETRAC weights (`CLASS_MAPPING_MODE=detrac`) are supplied.
- **Monocular Parking Inference:** Dwell-based ROI classification (`potentially_parked`) cannot verify engine state, driver presence, or local parking regulations from video alone.
- **Small Distant Vehicles:** High-angle UA-DETRAC cameras include tiny far-field cars contributing missed detections (raw detector recall `0.8203` at `conf=0.30`).
- **Camera Stream Caveats:** Local webcam capture (`cv2.VideoCapture(0)`) was verified on macOS; external IP/RTSP streams depend on network reachability and FFmpeg codec support (verified via deterministic mocked captures). Browser-side remote WebRTC capture is not included (`streamlit-webrtc` not installed).
- **Local Deployment Scope:** Ollama integration expects a local daemon (`http://localhost:11434`); when unavailable, the chatbot falls back deterministically from stored SQLite metrics.
