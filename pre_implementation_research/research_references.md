# Pre-Implementation Research & Technical Decision Records

**Project:** AI-Powered Vehicle Detection, Tracking, and Conversational Traffic Analytics System  
**Phase:** Phase 1 — Research Before Implementation  
**Environment Audited:** Apple M1 Pro (`arm64`, macOS), Python 3.11.9, PyTorch 2.14.1 (`mps: True`, `cuda: False`), OpenCV 5.1.0, Ultralytics 8.4.229, SQLAlchemy 2.1.4, Streamlit 1.65.0, Ollama (`qwen3.5:4b` running locally on port 11434).

---

## Part 1 — Literature, Framework, and Dataset References

### 1. UA-DETRAC Dataset & Benchmark Protocol
- **Title:** UA-DETRAC: A New Benchmark and Protocol for Multi-Object Detection and Tracking (Wen et al., *Computer Vision and Image Understanding*, 2020)
- **Original Source URL:** https://arxiv.org/abs/1511.04136
- **Mirror / Access URLs Audited:**
  - Assignment reference: https://www.kaggle.com/datasets/bratjay/ua-detrac-orig (returned HTTP 404 during audit)
  - Active Hugging Face mirror: https://huggingface.co/datasets/abhineet123/ua_detrac
  - Active Kaggle mirror: https://www.kaggle.com/datasets/bharathkrishnak/ua-detrac
- **Purpose:** Establish the exact structure, resolution, frame rate, annotation format, vehicle taxonomy, and evaluation caveats of the UA-DETRAC traffic surveillance benchmark.
- **Key Learnings:** UA-DETRAC consists of 100 real-world traffic surveillance sequences (60 training, 40 testing) captured at $960 \times 540$ resolution and 25 fps, totaling over 140,000 frames and 1.21 million annotated vehicle bounding boxes across four weather/lighting conditions (cloudy, night, sunny, rainy). Official sequence-level XML annotations organize objects per `<frame num="...">` with `<target id="...">`, `<box left top width height/>`, and `<attribute vehicle_type="..." occlusion="..." truncation_ratio="..."/>`, defining four vehicle categories (`car`, `bus`, `van`, `others` where trucks/tankers fall under `others`) alongside `<ignored_region>` polygons marking distant or irrelevant traffic areas where ground-truth labels are omitted. Crucially, inspecting the live `abhineet123/ua_detrac` Hugging Face mirror revealed that community repackagings often collapse `vehicle_type` into a single `vehicle` class in `annotations.csv` while preserving `target_id` and `ignored` boxes.
- **Project Relevance:** Prevents false assumptions about dataset availability and label granularity. Our data loader and evaluator must support both official UA-DETRAC sequence XMLs (with `vehicle_type` and `ignored_region`) and the live `abhineet123/ua_detrac` `annotations.csv` format, filter predictions overlapping `ignored_region` during evaluation so unannotated background cars do not artificially deflate precision, and assemble 25 fps `.mp4` sequences cleanly from frame directories.

---

### 2. Real-Time Vehicle Detection Architectures (YOLO11 / YOLOv8 vs. Faster R-CNN vs. SSD)
- **Title:** Ultralytics YOLO11 Documentation & Architectural Benchmarks
- **Original Source URL:** https://docs.ultralytics.com/models/yolo11/
- **Companion References:**
  - Faster R-CNN (Ren et al., NeurIPS 2015): https://arxiv.org/abs/1506.01497
  - SSD: Single Shot MultiBox Detector (Liu et al., ECCV 2016): https://arxiv.org/abs/1512.02325
- **Purpose:** Evaluate single-stage anchor-free detectors (YOLO11 / YOLOv8) against classical two-stage (Faster R-CNN) and anchor-based single-stage (SSD) architectures for multi-scale traffic video streams on Apple Silicon (MPS/CPU).
- **Key Learnings:** Faster R-CNN uses a two-stage pipeline (Region Proposal Network + RoI classifier/regressor) that achieves strong precision on overlapping objects, but incurs high per-frame latency (~5–15 FPS even on discrete GPUs, and sub-5 FPS on laptop CPU/MPS), making interactive video ingestion sluggish. SSD improves speed via multi-scale default anchor boxes across feature maps, yet struggles on distant, small vehicles typical of elevated traffic cameras in UA-DETRAC ($960 \times 540$) where bounding boxes can be as small as $25 \times 20$ pixels. Ultralytics YOLO11 (building on YOLOv8's anchor-free decoupled head and PAN-FPN multi-scale feature pyramid) introduces C3k2 and C2PSA attention blocks that achieve higher COCO mAP with ~22% fewer parameters than YOLOv8 equivalents. Furthermore, COCO-pretrained YOLO11 weights natively provide classes `1: bicycle`, `2: car`, `3: motorcycle`, `5: bus`, and `7: truck` — notably **omitting** a distinct `van` class.
- **Project Relevance:** Justifies selecting `yolo11n.pt` (with configurable fallback/upgrade to `yolo11s.pt` or custom UA-DETRAC weights) running on Apple MPS/CPU, and mandates an explicit, documented class-mapping layer (`COCO_TO_VEHICLE_CATEGORY`) rather than fabricating `van` predictions from COCO weights.

---

### 3. Multi-Object Tracking Algorithms (ByteTrack vs. DeepSORT vs. SORT)
- **Title:** ByteTrack: Multi-Object Tracking by Associating Every Detection Box (Zhang et al., ECCV 2022)
- **Original Source URL:** https://arxiv.org/abs/2110.06864
- **Companion References:**
  - SORT: Simple Online and Realtime Tracking (Bewley et al., ICIP 2016): https://arxiv.org/abs/1602.00763
  - DeepSORT: Simple Online and Realtime Tracking with a Deep Association Metric (Wojke et al., ICIP 2017): https://arxiv.org/abs/1703.07402
- **Purpose:** Select a tracking-by-detection algorithm that preserves vehicle identities across temporary occlusions without introducing prohibitive appearance-embedding compute overhead.
- **Key Learnings:** SORT pairs a constant-velocity Kalman Filter with Hungarian assignment over Bounding Box IoU, keeping overhead near zero but failing whenever brief occlusions cause detection confidence to drop below a rigid threshold, resulting in frequent ID switches. DeepSORT mitigates ID switches by running an external CNN Re-ID embedding extractor per cropped bounding box and combining Mahalanobis motion distance with cosine appearance distance; however, in traffic footage many cars share near-identical silhouettes/colors (e.g., white sedans from a high CCTV angle), reducing Re-ID discriminability while multiplying per-frame inference time by the number of active vehicles. ByteTrack solves occlusion recovery using a two-stage data association: Stage 1 matches high-confidence detections ($\ge \tau_{\text{high}}$) to active Kalman tracks via IoU/GIoU, and Stage 2 matches remaining unmatched tracks against **low-confidence** detections ($\tau_{\text{low}} \le s < \tau_{\text{high}}$) rather than discarding them. On MOT17, ByteTrack achieved 80.3 MOTA and 77.3 IDF1 at real-time speed without a Re-ID network.
- **Project Relevance:** Directly determines our tracking architecture: a pure-Python/NumPy/SciPy Kalman-filter + two-stage Hungarian ByteTrack implementation (using `scipy.optimize.linear_sum_assignment` and IoU cost, plus configurable track buffer for missed frames) decouples tracking cleanly from Ultralytics' internal tracker state and works deterministically on any detector output or unit-test synthetic detection stream.

---

### 4. Virtual Line Crossing & Direction-Aware Vehicle Counting
- **Title:** Supervision LineZone & Geometric Segment Intersection Counting Methods
- **Original Source URL:** https://supervision.roboflow.com/latest/detection/tools/line_zone/
- **Companion Reference:** Ultralytics Object Counting Guide — https://docs.ultralytics.com/guides/object-counting/
- **Purpose:** Design an exact, direction-aware virtual line-crossing algorithm resistant to jitter, bounding-box oscillation, and multi-frame visibility.
- **Key Learnings:** Naive coordinate thresholding (e.g., `cy > line_y`) either counts a vehicle on every frame it remains past the line or misses diagonal/angled camera lanes. Geometrically robust counting tracks each object's anchor trajectory $(p_{t-1}, p_t)$ (typically bottom-center of the bounding box for ground-plane contact stability, or centroid) against a directed line segment $\vec{AB}$. Using the 2D signed cross product $d(p) = (B_x - A_x)(p_y - A_y) - (B_y - A_y)(p_x - A_x)$, a crossing occurs only when $\text{sign}(d(p_{t-1}))$ and $\text{sign}(d(p_t))$ differ and the segment $p_{t-1}p_t$ intersects the finite span of $AB$ (bounded segment intersection, preventing phantom counts off the ends of a partial lane line). Direction (`in` vs. `out` / `A->B_left` vs. `A->B_right`) is determined deterministically by the sign transition ($- \to +$ vs. $+ \to -$). Combining this with a per-`track_id` counted-set / cooldown state prevents duplicate counts if a vehicle lingers on or oscillates slightly across the line.
- **Project Relevance:** Guides `src/counting/` to implement finite-segment cross-product intersection + per-`track_id` deduplication state + optional spatial-temporal re-ID merge protection if a brief track break occurs near the line.

---

### 5. Heuristic Parking & Stationary-Vehicle Detection in Surveillance Video
- **Title:** Spatio-Temporal Stationary Object Analysis in Traffic Surveillance (Review of ROI + Dwell-Time Heuristics)
- **Original Source URL:** https://docs.ultralytics.com/guides/security-alarm-system/
- **Companion Reference:** OpenCV Background Subtraction & Tracking Concepts — https://docs.opencv.org/4.x/d1/dc5/tutorial_background_subtraction.html
- **Purpose:** Formulate an explainable, configurable parking-detection state machine that avoids false positives from traffic queues or single-frame detection jitter.
- **Key Learnings:** In monocular 2D surveillance video, determining whether a vehicle is "legally parked" versus "stopped at a red light or congestion" cannot be resolved from a single frame alone. Pixel-wise background subtraction (MOG2/KNN) flags stationary objects into the background model over time, losing object identity and failing in windy/lighting-shifted scenes (such as UA-DETRAC's cloudy/night/unstable-camera sequences). Combining **tracked object positions** with **configured parking-zone polygons** (`cv2.pointPolygonTest`), **maximum spatial displacement** (e.g., anchor drift $\le \Delta_{\text{px}}$ over a sliding window to tolerate bounding-box jitter), and **minimum continuous dwell duration** ($T_{\text{parked}}$ seconds) creates a four-state lifecycle: `moving` $\to$ `temporarily_stopped` $\to$ `potentially_parked` $\to$ `exited_region`.
- **Project Relevance:** Directly shapes `src/parking/` so we label vehicles conservatively as `potentially_parked` only after crossing a configurable stationary threshold inside a designated parking ROI, and explicitly document monocular surveillance limitations (inability to verify engine state, driver presence, or parking signage).

---

### 6. Region Entry, Exit, and Occupancy Analytics
- **Title:** Polygon Zone Monitoring & Boundary-Transition State Machines for Traffic Analytics
- **Original Source URL:** https://docs.ultralytics.com/guides/trackzone/
- **Purpose:** Distinguish unique vehicle counts from boundary-crossing events (`entry`, `exit`, and `currently_inside` occupancy) cleanly.
- **Key Learnings:** Entry and exit analytics require tracking each `track_id`'s membership state (`outside` vs. `inside`) relative to one or more configured polygonal regions of interest (ROIs). An `entry` event fires strictly on an `outside -> inside` transition, and an `exit` event fires strictly on an `inside -> outside` transition, with a minimum hysteresis/debounce frame count to prevent boundary flicker. Crucially, a vehicle that enters and subsequently exits represents **one** unique tracked vehicle (`track_id`), **one** entry event, **one** exit event, and **zero** net occupancy change (`entries - exits`). Storing `entry_exit_events` separately from `vehicles` enables accurate auditability and allows queries like *"How many vehicles are currently inside?"* without double-counting.
- **Project Relevance:** Establishes the exact data model and state-transition rules in `src/entry_exit/` and `src/database/`.

---

### 7. Embedded Relational Database Design & Concurrency (SQLite WAL vs. PostgreSQL)
- **Title:** SQLite Appropriate Uses & Write-Ahead Logging (WAL) Documentation
- **Original Source URL:** https://www.sqlite.org/whentouse.html
- **Companion Reference:** https://www.sqlite.org/wal.html and PostgreSQL MVCC: https://www.postgresql.org/docs/current/mvcc.html
- **Purpose:** Select and justify a zero-friction, ACID-compliant relational storage engine suited for single-node video analytics sessions and interactive chatbot querying.
- **Key Learnings:** PostgreSQL offers full Multi-Version Concurrency Control (MVCC), role-based read-only users, and PostGIS/JSONB extensions, making it ideal for multi-node or high-concurrency multi-camera deployments. However, PostgreSQL requires running and configuring an external database server daemon, creating deployment friction in a portable take-home repository. SQLite runs embedded inside the Python process with zero setup, full relational foreign-key enforcement (`PRAGMA foreign_keys = ON`), B-tree indexing, and—when configured with `PRAGMA journal_mode = WAL`—supports concurrent readers (e.g., Streamlit UI + Chatbot querying past sessions) alongside a single writer without blocking reads. Furthermore, SQLite natively supports a read-only URI connection mode (`file:...?mode=ro`) to enforce hard read-only protection during any chatbot query path.
- **Project Relevance:** Selects SQLite + SQLAlchemy ORM/Core (with WAL mode, foreign keys, composite indexes, and read-only URI enforcement for chatbot access), while keeping SQLAlchemy portable if future migration to PostgreSQL is needed.

---

### 8. LLM Function Calling, Deterministic Analytics Grounding, and SQL Safety
- **Title:** Ollama Tool Calling & Defense-in-Depth Text-to-SQL Guardrails
- **Original Source URL:** https://ollama.com/blog/tool-calling
- **Companion References:**
  - LangGraph Stateful Agent Workflows: https://langchain-ai.github.io/langgraph/
  - OWASP Top 10 for LLM Applications (Excessive Agency & Improper Output Handling): https://genai.owasp.org/llm-top-10/
- **Purpose:** Architect a conversational traffic analytics interface where an LLM cannot hallucinate counts, mutate data, or reprocess raw video.
- **Key Learnings:** Allowing an LLM to generate arbitrary SQL directly against an application database introduces risks of syntax errors (especially with compact 4B–8B local models), schema hallucinations, and destructive statements (`DROP`, `DELETE`, `UPDATE`). Moreover, passing raw SQL through heavy orchestration frameworks like LangChain/LangGraph adds abstraction layers and brittle prompt templates when the analytical domain consists of well-defined operational metrics (vehicle counts by class, parking occupancy, entries/exits, activity summaries). A **controlled hybrid architecture**—mapping user intent to **predefined, parameterized Python/SQL analytics functions**, validating every LLM numerical claim against its corresponding metric before returning it, and restricting any dynamic SQL fallback through lexical/regex pre-validation (`SELECT`-only, single-statement, whitelisted tables, enforced `LIMIT`) paired with SQLite `mode=ro`, `PRAGMA query_only=ON`, and `sqlite3.Connection.set_authorizer`—guarantees deterministic numerical accuracy while leveraging the local LLM (`qwen3.5:4b` via Ollama) for natural-language fluency.
- **Project Relevance:** Defines `src/analytics/` (pure deterministic SQL/ORM metrics) and `src/chatbot/` (intent routing + parameterized analytics execution + grounded LLM synthesis + explicit handling of unsupported/missing-data queries).

---

### 9. Computer Vision Detection & Tracking Evaluation Metrics
- **Title:** Evaluating Multiple Object Tracking Performance: The CLEAR MOT Metrics (Bernardin & Stiefelhagen, *EURASIP Journal on Image and Video Processing*, 2008) & IDF1 (Ristani et al., ECCV 2016)
- **Original Source URL:** https://link.springer.com/article/10.1155/2008/246309
- **Companion References:**
  - IDF1 (Ristani et al., 2016): https://arxiv.org/abs/1609.01775
  - COCO Detection Evaluation Protocol: https://cocodataset.org/#detection-eval
- **Purpose:** Define mathematically rigorous, non-fabricated metrics to benchmark detection, tracking, counting, and chatbot grounding on real UA-DETRAC ground truth.
- **Key Learnings:** Detection quality is evaluated via IoU matching ($\text{IoU} \ge 0.50$) yielding Precision, Recall, F1-score, and AP@0.50. Crucially, on UA-DETRAC, detections falling inside annotated `ignored_region` boxes must be excluded from FP counts per official protocol. For tracking, CLEAR MOT defines **MOTA** $= 1 - \frac{\sum_t (\text{FN}_t + \text{FP}_t + \text{IDSW}_t)}{\sum_t \text{GT}_t}$, which captures detection errors plus identity switches (`IDSW`), while **IDF1** measures global trajectory-to-GT bipartite identity alignment via $\frac{2 \cdot \text{IDTP}}{2 \cdot \text{IDTP} + \text{IDFP} + \text{IDFN}}$, directly reflecting how well a tracker preserves the same vehicle ID across an entire sequence (essential for avoiding duplicate counts). Counting is evaluated via Absolute Counting Error $|\hat{N} - N|$ and Counting Accuracy $\max(0, 1 - \frac{|\hat{N} - N|}{\max(1, N)})$.
- **Project Relevance:** Implemented directly in `src/evaluation/` and verified in `tests/` and `outputs/` against the real UA-DETRAC sample sequence `MVI_20011`.

---

## Part 2 — Technical Decision Records

> **Evidence Classification Key:** Each decision distinguishes **[Literature]** (published papers/official docs), **[Architecture]** (structural & complexity analysis), **[Engineering Assumption]** (expected hardware/workload trade-offs not separately benchmarked locally), and **[Observed Experiment]** (measured directly on this workspace).

### Decision 1: Vehicle Detection Model
| Decision | Explanation |
|---|---|
| **Problem** | Detect and classify vehicles (`car`, `bus`, `truck`, etc.) across consecutive traffic surveillance video frames at practical speed on local hardware (Apple M1 Pro, no CUDA). |
| **Selected method** | **Ultralytics YOLO11n** (`yolo11n.pt`) with MPS/CPU acceleration and an explicit COCO-to-system class mapper (`class_mapping.py`), configurable to load custom fine-tuned weights. |
| **Alternatives** | 1. Faster R-CNN (`torchvision` ResNet50-FPN)<br>2. SSD (MobileNet/VGG backbone)<br>3. Traditional OpenCV (Haar cascades / MOG2 contour blobs)<br>4. YOLOv8n |
| **Why selected?** | **[Architecture / Literature]** Anchor-free single-stage PAN-FPN architecture handles multi-scale vehicles with minimal parameter overhead (~5.4 MB weights) and runs natively on PyTorch MPS/CPU. According to Ultralytics YOLO11 docs, C3k2/C2PSA blocks achieve higher COCO mAP with ~22% fewer parameters than comparable YOLOv8 variants. |
| **Why not alternatives?** | **[Literature / Engineering Assumption]** Faster R-CNN's two-stage RPN pipeline is substantially slower on laptop CPU/MPS hardware (not separately benchmarked locally). SSD struggles with small distant objects in high-angle CCTV frames. **[Architecture]** OpenCV MOG2/contour blobs cannot classify vehicle types (`car` vs `bus` vs `truck`) and fail under UA-DETRAC's `unstable` camera sequences. |
| **Evidence** | **[Observed Experiment]** `yolo11n.pt` loaded cleanly in Ultralytics 8.4.229 with native COCO IDs `{1: 'bicycle', 2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'}` and ran on `MVI_20011` (`mps` device) with separated raw-detector F1 and real-time throughput recorded in `outputs/evaluation_report.json`. |
| **Limitations** | Standard COCO weights lack a dedicated `van` class (vans are typically grouped into `car` or `truck`), and pretrained COCO accuracy degrades on small distant vehicles without UA-DETRAC fine-tuning. **Change trigger:** Fine-tune YOLO11 on UA-DETRAC XML / `thundarstrom/traffic-vehicle-detection` (`car`, `bus`, `truck`, `van`) when dedicated `van` separation is required. |

### Decision 2: Vehicle Tracking Algorithm
| Decision | Explanation |
|---|---|
| **Problem** | Maintain persistent, unique tracking IDs for vehicles across frames, survive brief occlusions/missed detections, and prevent duplicate counting. |
| **Selected method** | **ByteTrack** (custom modular implementation: 8-state Kalman Filter $[c_x, c_y, a, h, \dot{c}_x, \dot{c}_y, \dot{a}, \dot{h}]$ + two-stage Hungarian IoU association). |
| **Alternatives** | 1. SORT (Kalman + single-threshold IoU)<br>2. DeepSORT (Kalman + CNN Re-ID appearance embeddings)<br>3. Centroid nearest-neighbor tracking |
| **Why selected?** | **[Architecture / Literature]** ByteTrack recovers occluded or motion-blurred vehicles by associating unmatched tracks with low-confidence detections in Stage 2 without paying the latency cost of a Re-ID CNN. Keeping the tracker in pure Python/NumPy/SciPy inside `src/tracking/` ensures inspectable state and deterministic unit testing. |
| **Why not alternatives?** | **[Literature / Architecture]** SORT drops low-confidence boxes immediately, increasing ID switches during brief occlusions. DeepSORT runs an external Re-ID CNN per cropped bounding box per frame, adding inference overhead while offering limited benefit on visually similar top-down cars. Centroid tracking fails when boxes cross or change scale. |
| **Evidence** | **[Literature]** Zhang et al. (ECCV 2022) report 80.3 MOTA / 77.3 IDF1 on MOT17. **[Observed Experiment]** Our `ByteTracker` implementation was evaluated directly on 200 frames of UA-DETRAC `MVI_20011` (`outputs/evaluation_report.json`) and verified on synthetic occlusion/missed-frame unit tests. |
| **Limitations** | Pure motion/IoU tracking cannot re-link a vehicle after long complete occlusions (> `track_buffer_frames`) if it changes trajectory nonlinearly. **Change trigger:** Add camera motion compensation (CMC) or BoT-SORT/DeepSORT if severe pan-tilt-zoom shake or multi-second full occlusions dominate. |

### Decision 3: Database Engine
| Decision | Explanation |
|---|---|
| **Problem** | Persist video sessions, tracked vehicles, frame detections, position histories, counting events, parking states, and entry/exit events so analytics and chatbot queries run deterministically without reprocessing video. |
| **Selected method** | **SQLite** (WAL mode + `PRAGMA foreign_keys = ON`) accessed via **SQLAlchemy 2.x**. |
| **Alternatives** | 1. PostgreSQL<br>2. MySQL<br>3. DuckDB<br>4. Flat JSON/CSV files |
| **Why selected?** | **[Architecture]** Zero-configuration single-file persistence (`data/traffic_analytics.db`), full ACID transactions, relational foreign keys, composite indexing, native read-only URI mode (`mode=ro`) + `set_authorizer` for safe chatbot querying, and seamless portability via SQLAlchemy. |
| **Why not alternatives?** | **[Architecture / Engineering Assumption]** PostgreSQL/MySQL require external server daemon installation/lifecycle management, adding friction for single-node evaluation. DuckDB targets columnar OLAP bulk scans rather than transactional row/session ORM updates. JSON/CSV lack relational integrity and indexed querying. |
| **Evidence** | **[Literature]** SQLite WAL allows concurrent readers during writes (`sqlite.org/wal.html`). **[Observed Experiment]** Verified Python 3.11 `sqlite3` + `SQLAlchemy 2.1.4` WAL persistence, `mode=ro` + `set_authorizer` enforcement, and instant session retrieval without video reprocessing. |
| **Limitations** | Single-writer lock limits multi-process parallel camera ingestion at high scale. **Change trigger:** Swap `DATABASE_URL` in `.env` to PostgreSQL via SQLAlchemy if scaling to concurrent multi-camera worker daemons. |

### Decision 4: LLM Integration & Chatbot Architecture
| Decision | Explanation |
|---|---|
| **Problem** | Answer natural-language traffic analytics questions accurately using stored database records, without hallucinating numbers, mutating data, or reprocessing video. |
| **Selected method** | **Direct Local Ollama (`qwen3.5:4b`) Intent/Synthesis + Parameterized Analytics Layer + Metric-Aware Grounding Guard** (with lexical/regex pre-validated + SQLite-authorizer-enforced read-only SQL helper and deterministic fallback). |
| **Alternatives** | 1. Unrestricted LLM Text-to-SQL<br>2. LangChain `SQLDatabaseToolkit` / LangGraph multi-node agent<br>3. Cloud-only OpenAI/Gemini API |
| **Why selected?** | **[Architecture / Observed Experiment]** Direct Ollama HTTP API (`http://localhost:11434`) runs 100% locally on `qwen3.5:4b` (zero API cost, zero secret leakage, full offline privacy). Routing questions to deterministic, parameterized functions in `src/analytics/` guarantees exact calculations, while `validate_metric_claims()` checks every number against its specific metric before returning an answer. |
| **Why not alternatives?** | **[Observed Experiment / Architecture]** Unrestricted Text-to-SQL with compact 4B local models risks schema errors and unsafe queries. In our initial benchmark, `qwen3.5:4b` also misclassified an intent before prompt/routing refinement—confirming why deterministic intent routing + metric-aware validation is essential. LangChain/LangGraph add framework indirection unnecessary for scoped traffic analytics. |
| **Evidence** | **[Observed Experiment]** Verified `ollama` running locally with `qwen3.5:4b`, plus 10/10 grounded assignment answers and deterministic unit tests for swapped metrics, invented values, and adversarial prompts. |
| **Limitations** | 4B local model has narrower reasoning capacity on complex multi-hop phrasing than frontier cloud models. **Change trigger:** Enable an optional `OPENAI_API_KEY` or `GEMINI_API_KEY` provider adapter behind the same interface if complex open-ended queries are required. |

### Decision 5: Parking Detection Logic
| Decision | Explanation |
|---|---|
| **Problem** | Identify potentially parked vehicles inside configured parking regions without falsely flagging cars temporarily stopped in traffic or stationary for a single frame. |
| **Selected method** | **Position-in-ROI + Bounded Spatial Displacement + Temporal Stationary Duration State Machine** (`moving` $\to$ `temporarily_stopped` $\to$ `potentially_parked` $\to$ `exited_region`). |
| **Alternatives** | 1. Single-frame ROI presence check<br>2. Pure pixel motion / optical flow / MOG2 background subtraction<br>3. Speed-only threshold across whole frame |
| **Why selected?** | **[Architecture / Literature]** Combines spatial containment (vehicle bottom-center inside configured parking polygon), jitter-tolerant displacement check ($\Delta d \le \text{max\_jitter\_px}$ over window), and configurable dwell duration ($\ge T_{\text{parked}}$ seconds, e.g., 5–10s for short demo clips or 30s+ for real CCTV). Supports multiple independent zones keyed by `(zone_name, track_id)`. |
| **Why not alternatives?** | **[Architecture]** **Single-frame ROI:** Flags vehicles merely driving through a parking lane. **Pure motion/MOG2:** Loses vehicle IDs, merges overlapping parked cars, and breaks when lighting changes. **Whole-frame speed-only:** Falsely marks vehicles stopped at red lights in traffic lanes as parked. |
| **Evidence** | **[Literature / Observed Experiment]** Multi-frame temporal dwell filtering prevents transient 1–2s stops from triggering parking alerts; verified via multi-zone unit & edge-case tests (`tests/test_parking.py`, `tests/test_multi_zone_parking.py`). |
| **Limitations** | Monocular CCTV cannot observe ignition state, occupancy inside the cabin, or traffic-signal phase; long red-light queues intersecting a poorly drawn ROI can trigger `potentially_parked`. |

### Decision 6: Virtual Line Counting & Entry/Exit Logic
| Decision | Explanation |
|---|---|
| **Problem** | Count vehicles crossing directional virtual lines and track region entries/exits without duplicate counts across frames or missed angled crossings. |
| **Selected method** | **Directed Finite-Segment Cross-Product Intersection + Per-`track_id` Deduplication State** (for counting) and **Polygon Hysteresis Boundary Transition** (for entry/exit). |
| **Alternatives** | 1. Simple `cy > y_threshold` band crossing<br>2. Frame-by-frame occupancy delta (`count_t - count_{t-1}`) |
| **Why selected?** | **[Architecture]** Cross-product segment intersection works for arbitrary angled lines (horizontal, vertical, diagonal), prevents false counts outside line endpoints, determines crossing direction cleanly from sign flip, and uses tracked vehicle state so a vehicle lingering near a line is counted at most once per direction. |
| **Why not alternatives?** | **[Architecture]** **Horizontal band threshold:** Fails for angled camera lanes and breaks if a vehicle skips across a narrow band in 1 frame. **Occupancy delta:** Completely loses individual identity and directionality, oscillating wildly on single-frame detection drops. |
| **Evidence** | **[Observed Experiment]** Verified geometrically against normal crossing, repeated crossing, opposite direction exclusion, temporary detection loss, and ID-switch scenarios (`tests/test_counting.py`). |
| **Limitations** | If a tracker assigns a brand-new `track_id` immediately before and after the line (an ID switch right on the line), both IDs could cross and overcount by 1 unless mitigated by tracking stability (ByteTrack) and optional spatial cooldown. |
