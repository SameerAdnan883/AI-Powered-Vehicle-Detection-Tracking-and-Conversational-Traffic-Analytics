# FINAL AUDIT REPORT

**Project:** AI-Powered Vehicle Detection, Tracking, and Conversational Traffic Analytics System  
**Last Audit Date:** 2026-12-25  

---

## Part 1 — Core Engineering Audit Summary

| Audit area | Previous state | Correction | Verification |
|---|---|---|---|
| Configuration | Video/parking env vars missing from `Settings` & user-specific path in `app.py` | Wired `VIDEO_DEFAULT_FPS`, `VIDEO_MAX_FRAMES`, `PARKING_*` into `Settings`, `SceneAnalyticsConfig`, `pipeline.py`, `.env.example`; updated `.gitignore`; removed hardcoded user paths | File inspection & `pytest` |
| Detection evaluation | `benchmark.py` evaluated tracker-emitted boxes inside one combined pass | Separated `evaluate_raw_detections()` (pre-tracking boxes) from `evaluate_tracking()` with strict 1-to-1 Hungarian matching and separate report sections | 8 unit tests in `tests/test_evaluation.py` + `benchmark.py` run |
| Chatbot grounding | `_numbers_are_grounded()` only checked flat number membership in payload | Implemented clause-level metric validation (`src/chatbot/grounding.py`) checking metric-to-value pairs, zero/negative values, units/%, frame-vs-unique distinction, retry + deterministic override | 10 deterministic/mocked tests + live Ollama test in `tests/test_chatbot.py` |
| SQL security | Regex keyword/table check missed comma-joins, lacked `set_authorizer` | Blocked `UNION`/schema-qualifiers/comma-joins in `sql_guard.py`, added SQLite `mode=ro` + `PRAGMA query_only=ON` + `conn.set_authorizer` in `repository.py` | 20 SQL security tests in `tests/test_sql_security.py` |
| Documentation | Absolute local file-URI links; mixed literature/experiment claims | Converted to relative repository links; separated `[Literature]`, `[Architecture]`, `[Engineering Assumption]`, and `[Observed Experiment]` in `research_references.md`; synchronized all 20 report sections | Link/file existence check & manual audit |

---

## Part 2 — Command Center, Performance & UI Enhancements Audit

| Area | Implementation | Verification | Status |
|---|---|---|---|
| Interactive Counting Line & Persistence | HTML5 Canvas (`src/components/counting_line_canvas/`) with draw/move/A-B handles, resolution-scaled `A`/`B` markers & outlined direction arrows, plus `epoch` + `event_id` + `ack_event_id` snapback guard | 8 tests in `tests/test_scene_setup.py` + 5 regression tests in `tests/test_line_state_persistence.py` | Verified |
| Single-Direction Counting | `VirtualLineCounter(..., selected_direction)` (`a_to_b`, `b_to_a`, `both`) storing opposite-direction count separately | 7 tests in `tests/test_counting.py` | Verified |
| Multi-Zone Parking Editor & Independent Monitoring | Canvas drag-create rectangles (`Zone 1`, `Zone 2`, …), 8 resize handles, move/select/rename/delete/clear, distinct colors, per-`(zone_name, track_id)` tracking & duplicate `potentially_parked` suppression (`ParkingDetector` + `TrafficRepository`), collapsible `st.expander()` panels & developer footer | 8 tests in `tests/test_multi_zone_parking.py` (incl. `AppTest` collapsed-by-default & footer checks) | Verified |
| Performance Optimization | `VehicleDetector` cache/warmup + COCO class filter `[1,2,3,5,7]`, tight-ROI slice blending + `in_place=True`, async `VideoWriter`, 30-frame SQLite batching (`_BatchedFrameWriter`), 720px JPEG UI preview encoding | 4 tests in `tests/test_performance_optimizations.py` + 910-frame 4K & 200-frame UA-DETRAC benchmarks | Verified |
| Live Camera Mode | `LocalCameraSource` & `IPCameraSource` (`BaseVideoSource`) with `sanitize_stream_url()` credential masking & resource cleanup | Physical macOS `cv2.VideoCapture(0)` (`1920x1080`) + 5 mocked stream/reconnect tests in `tests/test_live_camera.py` | Verified (`IPCameraSource` mocked) |

---

## Part 3 — Current Verified Benchmarks & Test Suite

### Test Suite Results
- **Offline Test Suite (`python3 -m pytest -v -m "not live_ollama"`):** **88 passed, 1 deselected in 11.60s**.
- **Full Test Suite (`python3 -m pytest -v`):** **89 passed in 15.95s** (0 failed, 0 skipped; includes live Ollama `qwen3.5:4b` grounding test and physical macOS webcam test).
- **Database Preservation:** `data/traffic_analytics.db` preserves baseline Session `1` (`MVI_20011_benchmark`, `status='completed'`, `200` frames).

### UA-DETRAC `detrac_1_MVI_20011` (`outputs/evaluation_report.json`)
- **Raw Detection (`yolo11n.pt`, IoU $\ge 0.50$):** Precision = **0.8998 (89.98%)**, Recall = **0.8203 (82.03%)**, F1 = **0.8582 (85.82%)**, Mean IoU = **0.8400 (84.00%)** (`44.64 FPS` recorded in `outputs/evaluation_report.json`; **47.98 FPS** measured post-optimization with identical accuracy).
- **Tracking (`ByteTracker`, IoU $\ge 0.50$):** MOTA = **0.7316 (73.16%)**, IDF1 = **0.8144 (81.44%)**, IDSW = **9**, Precision = **0.9478**, Recall = **0.7784**, F1 = **0.8548**, Tracker-only **2,154.31 FPS**.

### 910-Frame 4K Video Benchmark (`2160×3840 @ 30.0 FPS`, Session 7 Config)
- **Before:** `154.42 sec` (`5.9 FPS`, `910` frames).
- **After:** **`33.23 sec` (`27.39 FPS`, `910` frames)** on identical Session 7 config (`counting_direction="b_to_a"`, matching `50` unique vehicles, `6` passed, `1` opposite, `34` entries, `9` exits).

---

## Known Limitations & Outstanding Repository Items

- **Technical Limitations:** COCO weights exclude `van`; far-field small UA-DETRAC vehicles reduce raw recall (`82.03%`); monocular ROI parking cannot inspect ignition/occupancy state; IP RTSP/MJPEG streams are mocked rather than tested against physical IP camera hardware; remote browser WebRTC (`streamlit-webrtc`) is not bundled.
- **Git / GitHub & Cloud Status:** The project directory is currently not initialized as a Git repository (`git status` reports `.git` absent), no GitHub remote or CLI auth is configured, and no Streamlit Community Cloud app config (`.streamlit/`) exists yet. All source, config, `.gitignore`, `.env.example`, and documentation files are prepared for user-authorized `git init`, push, and Streamlit Cloud connection (with `packages.txt` / `opencv-python-headless` noted for Linux cloud deployment).
