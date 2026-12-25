"""Metric-aware numerical grounding validation for chatbot responses."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple


@dataclass(frozen=True)
class GroundingResult:
    is_valid: bool
    reason: str = ""


_UNSUPPORTED_UNIT_RE = re.compile(
    r"(?:\b\d+(?:\.\d+)?\s*%|\bpercent\b|\bkm/h\b|\bmph\b|\bkph\b|\bmiles\b)",
    flags=re.IGNORECASE,
)

_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])(-?\d+(?:\.\d+)?)(?![A-Za-z0-9_])")


def _collect_allowed_numbers(payload: Dict[str, Any]) -> Set[str]:
    allowed: Set[str] = set()

    def _walk(obj: Any) -> None:
        if isinstance(obj, bool):
            return
        if isinstance(obj, int):
            allowed.add(str(obj))
        elif isinstance(obj, float):
            allowed.add(str(obj))
            allowed.add(str(int(obj)))
            allowed.add(f"{obj:.1f}")
            allowed.add(f"{obj:.2f}")
        elif isinstance(obj, dict):
            for v in obj.values():
                _walk(v)
        elif isinstance(obj, list):
            for v in obj:
                _walk(v)
        elif isinstance(obj, str):
            for m in _NUMBER_RE.findall(obj):
                allowed.add(m)

    _walk(payload)
    return allowed


def _build_expected_metric_map(intent: str, payload: Dict[str, Any]) -> Dict[str, float | int]:
    """Map canonical metric keys to exact deterministic database values."""
    expected: Dict[str, float | int] = {}
    direct_keys = (
        "session_id",
        "processed_frames",
        "total_vehicles_detected",
        "total_frame_detections",
        "total_vehicles_passed",
        "cars_passed",
        "trucks_passed",
        "buses_passed",
        "vans_passed",
        "combined_trucks_and_buses",
        "currently_parked_count",
        "temporarily_stopped_count",
        "total_entries",
        "total_exits",
        "vehicles_currently_inside",
        "entry_exit_difference",
        "most_frequent_detected_count",
        "most_frequent_passed_count",
    )
    for k in direct_keys:
        if k in payload and isinstance(payload[k], (int, float)) and not isinstance(payload[k], bool):
            expected[k] = payload[k]

    req_cats = payload.get("requested_categories") or {}
    if isinstance(req_cats, dict):
        for cat, val in req_cats.items():
            if isinstance(val, (int, float)):
                expected[f"passed_{cat}"] = val

    passed_cats = payload.get("passed_by_category") or {}
    if isinstance(passed_cats, dict):
        for cat, val in passed_cats.items():
            if isinstance(val, (int, float)):
                expected[f"passed_{cat}"] = val

    det_cats = payload.get("detected_by_category") or {}
    if isinstance(det_cats, dict):
        for cat, val in det_cats.items():
            if isinstance(val, (int, float)):
                expected[f"detected_{cat}"] = val

    passed_dirs = payload.get("passed_by_direction") or {}
    if isinstance(passed_dirs, dict):
        for d, val in passed_dirs.items():
            if isinstance(val, (int, float)):
                expected[f"direction_{d}"] = val

    if intent == "list_sessions" and isinstance(payload.get("sessions"), list):
        expected["session_count"] = len(payload["sessions"])

    return expected


def _parse_number(token: str) -> float:
    return float(token)


def _numbers_match(observed: str, expected_val: float | int) -> bool:
    try:
        return abs(_parse_number(observed) - float(expected_val)) <= 1e-2
    except ValueError:
        return False


def validate_metric_claims(
    answer: str,
    intent: str,
    payload: Dict[str, Any],
) -> GroundingResult:
    """Validate that all numbers in an LLM answer match both payload values AND their metrics."""
    if not answer or not answer.strip():
        return GroundingResult(False, "Empty response")

    # 1. Reject unsupported units/percentages not computed in payload
    if _UNSUPPORTED_UNIT_RE.search(answer):
        return GroundingResult(
            False, "Response contains unsupported units or percentages not derived from database."
        )

    # 2. Reject any number absent from the retrieved database payload
    allowed_nums = _collect_allowed_numbers(payload)
    all_nums = _NUMBER_RE.findall(answer)
    for num in all_nums:
        if num not in allowed_nums:
            return GroundingResult(
                False, f"Unverified numeric value '{num}' absent from database payload."
            )

    expected = _build_expected_metric_map(intent, payload)
    if not expected:
        return GroundingResult(True)

    # 3. Clause-level metric-to-value verification (catches swapped metrics, e.g., entries <-> exits)
    # Split on punctuation and conjunctions while preserving "difference between entries and exits"
    protected = re.sub(
        r"\bdifference\s+between\s+entries\s+and\s+exits\b",
        "entry_exit_difference_phrase",
        answer,
        flags=re.IGNORECASE,
    )
    sentences = [s.strip() for s in re.split(r"[.;\n]+", protected) if s.strip()]

    for sentence in sentences:
        sent_low = sentence.lower()
        sent_context_detected = bool(re.search(r"\bdetected\b|\bidentified\b|\bunique\b", sent_low))
        sent_context_passed = bool(re.search(r"\bpassed\b|\bcrossed\b", sent_low))

        clauses = [
            c.strip()
            for c in re.split(r"[,]+|\band\b|\bwhile\b|\bwhereas\b|\bout of\b", sentence)
            if c.strip()
        ]

        for clause in clauses:
            nums_in_clause = _NUMBER_RE.findall(clause)
            if not nums_in_clause:
                continue

            c_low = clause.lower()

            # Skip pure session-label prefixes like "In session 1"
            if len(nums_in_clause) == 1 and re.search(r"\bsession\s+" + re.escape(nums_in_clause[0]) + r"\b", c_low):
                if "session_id" in expected and not _numbers_match(nums_in_clause[0], expected["session_id"]):
                    return GroundingResult(False, f"Session ID mismatch: got {nums_in_clause[0]}, expected {expected['session_id']}")
                continue

            checks: List[Tuple[str, str, Optional[float | int]]] = []

            if "entry_exit_difference_phrase" in c_low or re.search(r"\bdifference\b|\bnet\b", c_low):
                if "entry_exit_difference" in expected:
                    checks.append(("entry_exit_difference", "entry_exit_difference", expected["entry_exit_difference"]))

            if re.search(r"\b(entr(?:y|ies)|entered)\b", c_low) and "total_entries" in expected:
                checks.append(("entries", "total_entries", expected["total_entries"]))
            if re.search(r"\b(exits?|exited)\b", c_low) and "total_exits" in expected:
                checks.append(("exits", "total_exits", expected["total_exits"]))
            if re.search(r"\bcurrently\s+inside\b|\binside\b", c_low) and "vehicles_currently_inside" in expected:
                checks.append(("vehicles_inside", "vehicles_currently_inside", expected["vehicles_currently_inside"]))

            clause_is_parking = False
            if re.search(r"\btemporarily\s+stopped\b", c_low) and "temporarily_stopped_count" in expected:
                checks.append(("temporarily_stopped", "temporarily_stopped_count", expected["temporarily_stopped_count"]))
                clause_is_parking = True
            elif re.search(r"\bparked\b|\bparking\b", c_low) and "currently_parked_count" in expected:
                clause_is_parking = True
                if not re.search(r"\bseconds?\b|\bs\b|\bid\b", c_low):
                    checks.append(("currently_parked", "currently_parked_count", expected["currently_parked_count"]))

            if re.search(r"\bframe[- ]level\s+detections?\b|\bbounding\s+box\s+detections?\b|\bbox\s+detections?\b", c_low):
                if "total_frame_detections" in expected:
                    checks.append(("frame_detections", "total_frame_detections", expected["total_frame_detections"]))
            elif re.search(r"\bframes?\b", c_low) and not re.search(r"\bdetections?\b", c_low):
                if "processed_frames" in expected:
                    checks.append(("processed_frames", "processed_frames", expected["processed_frames"]))
                else:
                    return GroundingResult(False, f"Clause mentions 'frames' with '{nums_in_clause[0]}' without processed_frames in scope.")

            if re.search(
                r"\bunique\s+vehicles?\b|\bvehicles?\s+(?:were\s+|have\s+been\s+|are\s+)?detected\b|\btotal\s+(?:number\s+of\s+)?vehicles?\s+(?:were\s+)?detected\b",
                c_low,
            ):
                if "total_vehicles_detected" in expected:
                    checks.append(("total_vehicles_detected", "total_vehicles_detected", expected["total_vehicles_detected"]))

            if re.search(r"\btrucks?\s+(?:and|&)\s+bus(?:es)?\b|\bbus(?:es)?\s+(?:and|&)\s+trucks?\b", c_low):
                if "combined_trucks_and_buses" in expected:
                    checks.append(("trucks_and_buses", "combined_trucks_and_buses", expected["combined_trucks_and_buses"]))
            elif not clause_is_parking:
                is_det_clause = bool(re.search(r"\bdetected\b|\bidentified\b|\bunique\b", c_low))
                is_pass_clause = bool(re.search(r"\bpassed\b|\bcrossed\b", c_low))
                for cat in ("car", "truck", "bus", "van", "motorcycle", "bicycle"):
                    cat_pat = rf"\b{cat}(?:s|es)?\b"
                    if re.search(cat_pat, c_low):
                        if (is_det_clause or (not is_pass_clause and sent_context_detected and not sent_context_passed)) and f"detected_{cat}" in expected:
                            checks.append((f"detected_{cat}", f"detected_{cat}", expected[f"detected_{cat}"]))
                        elif f"passed_{cat}" in expected:
                            checks.append((f"passed_{cat}", f"passed_{cat}", expected[f"passed_{cat}"]))
                        elif f"{cat}s_passed" in expected:
                            checks.append((f"passed_{cat}", f"{cat}s_passed", expected[f"{cat}s_passed"]))
                        elif f"detected_{cat}" in expected:
                            checks.append((f"detected_{cat}", f"detected_{cat}", expected[f"detected_{cat}"]))

            if re.search(r"\bpassed\b|\bcrossed\b", c_low) and not checks and "total_vehicles_passed" in expected:
                checks.append(("total_vehicles_passed", "total_vehicles_passed", expected["total_vehicles_passed"]))

            if re.search(r"\binbound\b", c_low) and "direction_inbound" in expected:
                checks.append(("inbound", "direction_inbound", expected["direction_inbound"]))
            if re.search(r"\boutbound\b", c_low) and "direction_outbound" in expected:
                checks.append(("outbound", "direction_outbound", expected["direction_outbound"]))

            # Unified check: every referenced metric in the clause must match a distinct number in the clause
            if checks:
                remaining = list(nums_in_clause)
                for label, _, exp_val in checks:
                    if exp_val is None:
                        continue
                    match_idx = next(
                        (i for i, tok in enumerate(remaining) if _numbers_match(tok, exp_val)),
                        None,
                    )
                    if match_idx is None:
                        return GroundingResult(
                            False,
                            f"Metric mismatch for '{label}': expected {exp_val} in clause '{clause}'.",
                        )
                    remaining.pop(match_idx)

    return GroundingResult(True)
