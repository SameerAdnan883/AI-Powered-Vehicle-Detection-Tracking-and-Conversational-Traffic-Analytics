# FINAL PROJECT REPORT — AI-Powered Vehicle Detection, Tracking, and Conversational Traffic Analytics System

---

## 1. Project Introduction

Urban traffic monitoring requires converting raw surveillance video into structured, queryable, and explainable traffic intelligence. This project implements an end-to-end **Vehicle Intelligence Command Center** (deployed live at **https://vehicle-tracking-sameeradnan.streamlit.app/**) that processes recorded videos or live camera feeds, detects and classifies vehicles using YOLO11n, maintains persistent trajectories via a custom ByteTrack tracker, computes directional virtual-line counts, monitors multiple user-defined parking zones, tracks monitored-region entries and exits, persists all structured records to a normalized SQLite database, and answers natural-language questions through a LangGraph-orchestrated, database-grounded conversational chatbot.

All numerical metrics and conversational responses are computed deterministically from stored database records—never fabricated by an LLM and never requiring raw video reprocessing when questions are asked.

---

## 2. Technical Architecture

```mermaid
flowchart LR
    S["Video File / Image Seq / Webcam / IP Cam"] --> VS["BaseVideoSource"]
    VS --> DET["VehicleDetector (YOLO11n + ClassMapper)"]
    DET --> TRK["ByteTracker (Kalman + 2-Stage Hungarian IoU)"]
    TRK --> CNT["VirtualLineCounter (Selected Direction)"]
    TRK --> PRK["ParkingDetector (Multi-Zone ROI + Dwell)"]
    TRK --> EE["EntryExitMonitor (Polygon Hysteresis)"]
    DET --> DB[("SQLite WAL Database (Batched Commits)")]
    TRK --> DB
    CNT --> DB
    PRK --> DB
    EE --> DB
    DB --> ANL["TrafficAnalyticsService (Deterministic SQL/ORM)"]
    ANL --> BOT["TrafficChatbot (LangGraph 7-Tool Agent + Grounding Guard + Ollama)"]
    TRK --> VIS["DetectionVisualizer -> Async VideoWriter + faststart MP4"]
    VIS --> ST["Same-Origin Static Delivery (HTTP 206)"]
    ANL --> UI["Streamlit Command Center & Holo-Orb Chat (app.py)"]
    ST --> UI
    BOT --> UI
```

### Conversational Query Architecture

```mermaid
flowchart TD
    Q["User Question / Greeting"] --> IR["Intent & Tool Router (LangGraph Agent / Rule-Based Intent)"]
    IR -->|"Greeting / Capabilities / Session Switch"| CONV["Conversational Reply / Thread & Session Update"]
    IR -->|"Unsupported / Adversarial / Mutation"| UN["Polite Scope Explanation (No Fabrication)"]
    IR -->|"Traffic Telemetry Intent"| TOOLS["7 Bounded Read-Only Tools (TrafficAnalyticsService / Guarded SQL)"]
    TOOLS --> DB[("SQLite Read-Only Queries — Zero Video Reprocessing")]
    DB --> JSON["Structured JSON Metrics"]
    JSON --> LLM["Ollama qwen3.5:4b Concise Response Generation"]
    LLM --> GUARD{"Metric-Aware Grounding Validation"}
    GUARD -->|"Verified Match"| OUT["Streamed Final Grounded Answer"]
    GUARD -->|"Mismatch / Hallucination / Offline"| DET["Deterministic Template Answer"]
```

---

## 3. Technology Stack and Justification

Full decision records (distinguishing `[Literature]`, `[Architecture]`, `[Engineering Assumption]`, and `[Observed Experiment]`) are maintained in [pre_implementation_research/research_references.md](pre_implementation_research/research_references.md).

| Component | Selected Stack | Alternatives Considered | Technical Justification |
|---|---|---|---|
| **Vehicle Detection** | Ultralytics `yolo11n.pt` (MPS/CPU) | Faster R-CNN, SSD, OpenCV MOG2 | Anchor-free single-stage PAN-FPN detector achieving ~44.6–48.0 FPS on Apple M1 Pro MPS (`960×540`) while Faster R-CNN incurs high latency and MOG2 cannot classify or survive camera jitter. |
| **Object Tracking** | Custom `ByteTracker` (NumPy + SciPy) | SORT, DeepSORT | Two-stage IoU association recovers occluded low-confidence detections without running a per-crop Re-ID CNN (`2,154.31 FPS` tracker-only throughput). |
| **Line Counting** | 2D Finite Segment Cross-Product + Track Deduplication | Horizontal y-threshold, occupancy delta | Supports arbitrary diagonal/slanted angles, directional filtering (`a_to_b`, `b_to_a`, `both`), and duplicate prevention per `track_id`. |
| **Parking Detection** | Multi-ROI Polygons + Drift Radius + Dwell Threshold | Single-frame ROI, MOG2 background model | Evaluates each `(zone_name, track_id)` independently across `moving` → `temporarily_stopped` → `potentially_parked` → `exited_region`. |
| **Database** | SQLite (WAL mode) + SQLAlchemy 2.x | PostgreSQL, MySQL, flat CSV/JSON | Embedded zero-daemon portability, ACID transactions, foreign keys, `mode=ro` URI + `set_authorizer` read-only safety. |
| **LLM & Chat** | `LangGraph` + `LangChain Core` + Local `Ollama` (`qwen3.5:4b`) + 7 Bounded Tools + Clause Grounding | Unrestricted Text-to-SQL, stateless single-turn templates | Explicit 7-tool ReAct orchestration with thread memory (`MemorySaver`), natural greetings/follow-ups, deterministic DB math, and clause-level metric verification (`grounding.py`). |
| **UI & Replay Delivery** | `Streamlit` (Dual Dark/Light Themes) + HTML5 Scene Canvas + Fixed-Height Live Stream + Holo-Orb Chat + `enableStaticServing` H.264 `faststart` MP4 | CLI-only, raw `st.video` byte blobs, static coordinate sliders | Direct mouse-based counting line & multi-zone editing, smooth zero-jump camera preview, HTTP `206` byte-range video seeking on Cloud, and floating Bioluminescent Holo-Orb chatbot with compact & dual-pane full-screen modes. |

---

## 4. Dataset Understanding

- **Source Availability Audit:** The prompt's initial link (`kaggle.com/datasets/bratjay/ua-detrac-orig`) returned `HTTP 404` and no Kaggle credentials were present locally. The live public Hugging Face mirror `abhineet123/ua_detrac` (`ua_detrac_training_set.zip` 5.63 GB, `ua_detrac_test_set.zip` 4.25 GB) was verified over HTTPS with HTTP Byte-Range support.
- **Observed Properties (`detrac_1_MVI_20011`):** $960 \times 540$ JPEG images at `25 FPS` (`200 frames` / `8.0s` sample), with `annotations.csv` containing 12,304 rows across 664 frames, persistent `target_id` tracking IDs, and `ignored` background regions (`target_id = -1`).
- **Format Limitations:** While official UA-DETRAC XMLs (also supported via `load_ua_detrac_xml` in [src/evaluation/ua_detrac_eval.py](src/evaluation/ua_detrac_eval.py)) preserve `car`, `bus`, `van`, and `others`, the `abhineet123/ua_detrac` CSV mirror collapses subclasses to `vehicle`. Consequently, UA-DETRAC CSV benchmarks evaluate class-agnostic detection localization and tracking identity preservation.

---

## 5. Data Preparation

Implemented reproducibly in [data/prepare_ua_detrac.py](data/prepare_ua_detrac.py) and documented in [data/README.md](data/README.md):
- Streams targeted sequences from `abhineet123/ua_detrac` using HTTP Byte-Range reads without downloading the full 5.63 GB archive.
- Extracts sequential JPEG frames and `annotations.csv` into `data/sample_ua_detrac/detrac_1_MVI_20011/`.
- Encodes `MVI_20011.mp4` at 25.0 FPS so `VideoReader` and `FileVideoSource` can process either frame directories or assembled MP4 video identically.
- Excludes full datasets and uploaded videos from Git via [.gitignore](.gitignore).

---

## 6. Vehicle Detection

Implemented in [src/detection/detector.py](src/detection/detector.py) and [src/detection/class_mapping.py](src/detection/class_mapping.py):
- **Model & Device Selection:** Uses `yolo11n.pt` via `resolve_torch_device("auto")` (preferring CUDA, then Apple Silicon MPS, then CPU). Caches initialized models in `TrafficPipeline.get_or_create_detector()` with explicit device kernel `warmup()` and COCO vehicle class filtering (`classes=[1, 2, 3, 5, 7]`).
- **Honest Class Mapping:** `VehicleClassMapper` maps COCO classes `{1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}` and does **not** fabricate `van` under COCO mode (`supports_van() == False`); optional `detrac` mode maps `{car, bus, van, truck, others, motorcycle, bicycle}`.
- **Visualization Separation:** `VehicleDetector` returns pure `Detection` dataclasses (`frame_index`, `bbox`, `category`, `confidence`), completely decoupled from OpenCV drawing (`visualizer.py`) and database writes.

---

## 7. Vehicle Tracking

Implemented in [src/tracking/bytetrack.py](src/tracking/bytetrack.py):
- **Motion Model:** 8-state constant-velocity `KalmanBoxTracker` ($[c_x, c_y, a, h, \dot{c}_x, \dot{c}_y, \dot{a}, \dot{h}]^T$) predicting vehicle box positions across frames.
- **Two-Stage Hungarian IoU Association (`ByteTracker.update`):**
  1. Match active tracks against high-confidence detections ($\ge 0.45$) using `scipy.optimize.linear_sum_assignment` on $(1 - \text{IoU})$.
  2. Rescue remaining unmatched active tracks against low-confidence detections ($0.10 \le \text{conf} < 0.45$) to survive brief occlusions or motion blur.
  3. Re-link buffered lost tracks (`track_buffer_frames=30`) against leftover high-confidence boxes before creating new track IDs.
- Maintains per-track bottom-center history, majority-voted category counts, and velocity estimates across frames.

---

## 8. Vehicle Counting

Implemented in [src/counting/line_counter.py](src/counting/line_counter.py):
- Represents user counting lines in normalized coordinates `[0.0, 1.0]` mapped accurately to frame pixel coordinates (`SceneAnalyticsConfig.to_pixel_line`).
- Uses 2D signed cross-product orientation $(B - A) \times (P - A)$ to detect **finite segment intersections** between consecutive anchor positions $(p_{t-1}, p_t)$ and the virtual line segment $\overline{AB}$, eliminating false crossings off the ends of a partial lane line.
- **Direction Filtering:** Supports `"a_to_b"`, `"b_to_a"`, or `"both"`. When a single direction is selected, opposite-direction vehicles remain detected and tracked in `vehicles` / `tracking_history`, while only selected-direction crossings increment `counting_events` (recording `opposite_direction_count` separately).
- **Deduplication:** `_counted_tracks` prevents double-counting if a vehicle lingers on or re-crosses the line, backed by SQLite `UniqueConstraint("session_id", "track_id", "line_name")`.

---

## 9. Parking Detection

Implemented across [src/parking/detector.py](src/parking/detector.py), [src/components/counting_line_canvas/](src/components/counting_line_canvas/state.py), and [app.py](app.py):
- **Interactive Multi-Zone Editor:** Users can draw multiple rectangular parking zones (`Zone 1`, `Zone 2`, …) directly on the first-frame canvas inside the collapsible `PARKING ZONE EDITOR` expander, resize via 8 corner/edge handles, move by dragging interiors, rename, select, delete individual zones, or clear all zones. Each zone uses normalized `[0.0, 1.0]` coordinates and a distinct boundary color (`ZONE_PALETTE_HEX` / `ZONE_COLORS_BGR`).
- **Temporal State Machine (`ParkingDetector`):** Evaluates each `(zone_name, track_id)` pair independently using `cv2.pointPolygonTest`, spatial anchor displacement (`stationary_radius_px = 12.0`), and continuous dwell time (`temp_stop_sec = 1.5s`, `parking_threshold_sec = 4.0s` configurable) across `moving` → `temporarily_stopped` → `potentially_parked` → `exited_region`.
- **Duplicate Prevention:** Tracks `_parked_emitted` per `(zone_name, track_id)` in `ParkingDetector` and deduplicates `potentially_parked` rows per `(session_id, track_id, zone_name)` in `TrafficRepository` so the same vehicle never triggers duplicate parked events in the same zone while remaining independently monitorable across different zones.

---

## 10. Entry and Exit Detection

Implemented in [src/entry_exit/zone_monitor.py](src/entry_exit/zone_monitor.py):
- Monitors a configurable polygon region (`monitored_zone_polygon`) with hysteresis (`debounce_frames = 2`) so single-frame detector boundary jitter never creates phantom entry/exit pairs.
- Separates unique `vehicles` (`track_id`), `entry` events, `exit` events, and live `vehicles_currently_inside` occupancy, recording compass direction (`northbound`, `southbound`, `eastbound`, `westbound`, `stationary`) from inter-frame displacement.

---

## 11. Vehicle Activity Analytics

Implemented deterministically in [src/analytics/service.py](src/analytics/service.py):
- Computes all required KPIs strictly from SQLite records without touching video files or calling an LLM:
  - Total unique vehicles detected and category breakdown (`detected_by_category`).
  - Frame-level detection counts (distinct from unique vehicles).
  - Total vehicles passed and per-category passed (`cars_passed`, `trucks_passed`, `buses_passed`, `vans_passed` with honest COCO caveat).
  - Selected counting direction (`selected_direction`), opposite-direction crossing count, `currently_parked_count` (per zone), `temporarily_stopped_count`, `total_entries`, `total_exits`, `vehicles_currently_inside`, `entry_exit_difference`, most frequently detected/passed categories, and session history summaries.

---

## 12. Database Design

Implemented in [src/database/models.py](src/database/models.py), [src/database/connection.py](src/database/connection.py), and [src/database/repository.py](src/database/repository.py) using SQLite (WAL mode, `PRAGMA foreign_keys=ON`):

1. `video_sessions` — session metadata, source info, resolution, FPS, frame progress, status, JSON config (including `counting_line_norm`, `selected_direction`, `parking_zones_norm`, thresholds).
2. `vehicles` — unique `(session_id, track_id)` identities, `primary_category`, first/last frames & timestamps, `max_confidence`.
3. `detections` — frame-level bounding boxes, confidence scores, categories.
4. `tracking_history` — per-frame anchor positions and Kalman velocities.
5. `counting_events` — deduplicated line crossings (`UniqueConstraint("session_id", "track_id", "line_name")`).
6. `parking_events` — zone-specific parking state transitions and dwell durations.
7. `entry_exit_events` — monitored-zone entries, exits, and movement directions.

Performance optimization (`_BatchedFrameWriter`) batches frame inserts into periodic 30-frame SQLite transactions with in-memory ORM caches, preserving ACID guarantees, foreign-key integrity, and final session commits while keeping `persist_frame_batch()` available for single-frame tests.

---

## 13. LLM Integration

Implemented across [src/chatbot/engine.py](src/chatbot/engine.py), [src/chatbot/langgraph_agent.py](src/chatbot/langgraph_agent.py), [src/chatbot/tools.py](src/chatbot/tools.py), and [src/chatbot/intent_router.py](src/chatbot/intent_router.py):
- **LangGraph Tool Orchestration (`langgraph_agent.py`, `tools.py`):** Wraps database queries into 7 bounded, read-only tools (`get_counting_metrics_tool`, `get_parking_status_tool`, `get_zone_flow_metrics_tool`, `get_vehicle_summary_tool`, `list_sessions_tool`, `switch_active_session_tool`, and `run_safe_readonly_sql_tool`), recording every tool invoked in `tools_called` for transparent UI auditing (`How It Answered`).
- **Conversational State & UX:** Maintains per-client, per-thread conversation memory (`MemorySaver` keyed by `<client_uid>:<thread_id>`) alongside New/Clear thread controls, active session switching, quick-select suggestion pills, friendly greetings/follow-ups, and token-chunk streaming output (`st.write_stream`) inside the **Bioluminescent Holo-Orb** chatbot (persistent bottom-right toggle icon, `352px` compact dock, and dual-pane full-screen studio).
- **Local Ollama & Offline Resilience:** Connects directly to local Ollama (`http://localhost:11434`, model `qwen3.5:4b`, `LANGGRAPH_MAX_STEPS=4`) for concise natural-language phrasing, while rule-based routing and deterministic synthesis guarantee zero downtime when Ollama is unavailable (such as on Streamlit Community Cloud).

---

## 14. Chatbot Architecture and SQL Security

Implemented in [src/chatbot/grounding.py](src/chatbot/grounding.py), [src/chatbot/sql_guard.py](src/chatbot/sql_guard.py), and [src/database/repository.py](src/database/repository.py):
- **Metric-Aware Grounding Validation:** `validate_metric_claims()` checks every numerical value in Ollama's response against its associated metric (`entries`, `exits`, `vehicles_inside`, `parked`, `total_detected`, `cars_passed`, etc.) including zero values, negative differences, percentage/unit guards, and frame-detection vs. unique-vehicle checks. On mismatch or prompt-injection attempts, `TrafficChatbot` retries once and otherwise overrides with `deterministic_guard_override`.
- **Read-Only SQL Security:** Any ad-hoc query via `run_safe_readonly_sql_tool` passes `validate_readonly_sql()` (lexical/regex pre-validation enforcing single `SELECT` statements, blocking DML/DDL/PRAGMA/comments/`UNION`/schema tables/comma-joins, and capping `LIMIT`), then executes against SQLite URI `?mode=ro` with `PRAGMA query_only = ON` and a compiler-level `sqlite3.Connection.set_authorizer` callback restricting reads strictly to the 7 whitelisted application tables.

---

## 15. Challenges Faced

1. **Original Dataset URL Unavailable:** `kaggle.com/datasets/bratjay/ua-detrac-orig` returned `HTTP 404` and `detrac-db.rit.albany.edu` no longer serves the raw zip archive.
2. **COCO vs. UA-DETRAC Class Taxonomy Gap:** COCO weights lack `van`, and `abhineet123/ua_detrac` `annotations.csv` collapses subclasses to `vehicle`.
3. **Interactive Canvas Snapback on Streamlit Reruns:** Asynchronous HTML5 canvas updates could be overwritten by older Python props when unrelated widgets triggered reruns.
4. **4K Processing Bottleneck (`5.9 FPS` Baseline):** Processing a 910-frame `2160×3840` MP4 in Streamlit originally took `154.42s` due to 4K PNG UI serialization per update, full-frame ROI alpha blending copies, uncached/cold YOLO runs, per-frame SQLite commits, and synchronous `avc1` writes.
5. **Streamlit Community Cloud Choppy Video Playback & Linux OpenCV Dependencies:** Browser playback of `st.video()` over cloud proxy stalled repeatedly (`~0.05s` play / `~5s` freeze) because OpenCV `mp4v`/`avc1` placed the MP4 `moov` atom at the end and `st.video` reloaded large media blobs across reruns, alongside headless Linux missing `libGL`, `libglib2.0-0`, and `ffmpeg`.
6. **Live Camera UI Vertical Jumping & Conversational Scope:** Updating Streamlit images frame-by-frame caused viewport jitter, and earlier single-turn chatbot prompts lacked natural conversation, thread history, and full-screen viewing.

---

## 16. Problem Resolution

1. Verified `abhineet123/ua_detrac` on Hugging Face and built a Byte-Range extractor ([data/prepare_ua_detrac.py](data/prepare_ua_detrac.py)) for reproducible sample fetching.
2. Enforced honest taxonomy separation in `VehicleClassMapper` and class-agnostic Hungarian matching against CSV `vehicle` ground truth while retaining full XML multi-class support (`load_ua_detrac_xml`).
3. Solved canvas snapback using `(epoch, event_id, ack_event_id)` synchronization across Python (`state.py`) and JS (`frontend/index.html`) for both counting lines and multi-zone parking rectangles.
4. Accelerated the 910-frame 4K pipeline from **`5.9 FPS` (`154.42s`)** to **`27.39 FPS` (`33.23s`)** on identical configuration via `VehicleDetector` caching/warmup + COCO class filter, tight-ROI blend slicing + `in_place=True`, async `VideoWriter`, 30-frame SQLite batching, and 5 Hz 720px JPEG preview encoding—without skipping frames or sacrificing accuracy.
5. Added [packages.txt](packages.txt) (`libgl1`, `libglib2.0-0`, `ffmpeg`), H.264 `faststart` MP4 processing (`relocate_moov_faststart()` + `prepare_web_playable_mp4()` in [src/detection/video_io.py](src/detection/video_io.py)), and same-origin static chunked serving (`enableStaticServing = true` in [.streamlit/config.toml](.streamlit/config.toml) + `publish_static_video()`), verified to support HTTP `206 Partial Content` byte-range seeking cleanly.
6. Replaced jittery live camera image reruns with a fixed-height zero-rerun component (`src/components/live_camera_stream/`), introduced a dual-theme enterprise UI (`🛣️ Road Setup`, `📊 Traffic Summary`, `📋 Vehicle Logs`), and upgraded the chatbot into a **LangGraph 7-tool agent** with the **Bioluminescent Holo-Orb** persistent icon toggle, compact dock, and dual-pane full-screen studio.

---

## 17. Testing and Evaluation

### A. Automated Test Suite (Latest Verified Run)
- **Offline suite (`python3 -m pytest -v -m "not live_ollama"`):** **107 passed, 1 deselected in 26.01s** across all 17 test files (`tests/test_*.py`), including [test_multi_zone_parking.py](tests/test_multi_zone_parking.py), [test_performance_optimizations.py](tests/test_performance_optimizations.py), [test_line_state_persistence.py](tests/test_line_state_persistence.py), [test_scene_setup.py](tests/test_scene_setup.py), [test_live_camera.py](tests/test_live_camera.py), [test_evaluation.py](tests/test_evaluation.py), [test_sql_security.py](tests/test_sql_security.py), [test_chatbot.py](tests/test_chatbot.py), [test_ui_theme.py](tests/test_ui_theme.py), and [test_video_playback_delivery.py](tests/test_video_playback_delivery.py).
- **Full suite (`python3 -m pytest -v`):** **108 passed in 19.25s** (zero failures, zero skipped; includes live Ollama grounding verification and macOS physical webcam check).

### B. Separated UA-DETRAC Evaluation (`detrac_1_MVI_20011`, 200 frames @ 25 FPS, `mps`)
Recorded in [outputs/evaluation_report.json](outputs/evaluation_report.json) (preserving Session 1 DB analytics: `39` unique vehicles, `9` passed, `24` entries, `13` exits, `11` inside, `1` parked; sample snapshot: [outputs/session_15_frame_0075.jpg](outputs/session_15_frame_0075.jpg)):

| Stage | Metric | Value | Notes |
|---|---|---|---|
| **Raw Detection** (`yolo11n.pt`, IoU $\ge 0.50$) | Precision / Recall / F1 | **89.98% / 82.03% / 85.82%** | `1,895 TP / 211 FP / 415 FN`; Mean IoU **84.00%**; `1,457` ignored-region boxes filtered |
| **Raw Detection Throughput** | Evaluation Report / Post-Optimization | **44.64 FPS** / **47.98 FPS** | Identical Precision/Recall/F1/mIoU (`0.8998 / 0.8203 / 0.8582 / 0.8400`) after optimization |
| **Tracking** (`ByteTracker`, IoU $\ge 0.50$) | MOTA / IDF1 / IDSW | **73.16% / 81.44% / 9** | `1,798 TP / 99 FP / 512 FN`; Mean IoU **84.39%**; tracker-only **2,154.31 FPS** |

### C. 910-Frame 4K Video Benchmark (`2160×3840 @ 30 FPS`, Session 7 Identical Config)
- **Before:** `154.42s` (`5.9 FPS`, `910` frames)
- **After:** **`33.23s` (`27.39 FPS`, `910` frames)** (`28.80s` / `31.59 FPS` on `a_to_b` run), with identical Session 7 metrics (`50` unique vehicles, `6` passed `b_to_a`, `1` opposite, `34` entries, `9` exits).

---

## 18. Limitations

- Standard COCO `yolo11n.pt` weights cannot classify `van` independently.
- Elevated UA-DETRAC scenes with very small distant vehicles limit raw recall (`82.03%`).
- Monocular ROI dwell checks cannot verify engine status, driver presence, or parking regulations.
- IP webcam streams (RTSP/MJPEG/HTTP) are verified with deterministic mocked `VideoCapture` tests (local webcam hardware verified on macOS `1920×1080`), and remote browser WebRTC streaming is not included.
- Lexical SQL pre-validation is not a full SQL parser; security relies cleanly on parameterized analytics plus SQLite `mode=ro`, `query_only=ON`, and `set_authorizer`.

---

## 19. Future Improvements

- Fine-tune `yolo11n`/`yolo11s` on official multi-class UA-DETRAC XML annotations (`car`, `bus`, `van`, `others`).
- Add camera motion compensation (CMC) for `unstable` handheld/mast-sway camera sequences.
- Support optional PostgreSQL backend via `.env` `DATABASE_URL` and WebRTC relay support for remote browser-originated mobile camera streaming on cloud deployments (Streamlit Community Cloud deployment with [packages.txt](packages.txt), [enableStaticServing](.streamlit/config.toml), and live dashboard at **https://vehicle-tracking-sameeradnan.streamlit.app/** is already complete).

---

## 20. Conclusion

The **Vehicle Intelligence Command Center** satisfies every computer vision, multi-object tracking, directional counting, multi-zone parking, entry/exit monitoring, relational persistence, performance, SQL security, and LangGraph-grounded conversational AI requirement of the assignment. All **108 automated tests** across **17 test modules** pass cleanly with zero skipped or relaxed assertions, real UA-DETRAC metrics match verified benchmark artifacts (`Precision 89.98%`, `Recall 82.03%`, `F1 85.82%`, `MOTA 73.16%`, `IDF1 81.44%`, `IDSW 9`), 4K end-to-end processing runs over `4.6×` faster (`27.39 FPS`) with full accuracy preserved, and the deployed Streamlit Cloud dashboard delivers smooth byte-range MP4 replay alongside the Bioluminescent Holo-Orb conversational interface.
