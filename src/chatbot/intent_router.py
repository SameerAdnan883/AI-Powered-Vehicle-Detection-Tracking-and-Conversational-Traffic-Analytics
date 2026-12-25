"""Intent identification and tool routing for conversational traffic analytics."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import requests

SUPPORTED_INTENTS = {
    "greeting",
    "capabilities",
    "cars_passed",
    "trucks_and_buses_passed",
    "category_passed",
    "parking_status",
    "entries_count",
    "exits_count",
    "currently_inside",
    "entry_exit_difference",
    "highest_category",
    "total_detected",
    "activity_summary",
    "list_sessions",
    "switch_session",
    "unsupported",
}


@dataclass
class IntentDecision:
    intent: str
    categories: List[str] = field(default_factory=list)
    reason: str = ""
    classifier_source: str = "rule_based"
    target_session_id: Optional[int] = None


_GREETING_RE = re.compile(
    r"^(?:hi+|hello+|hey+|good\s+(?:morning|afternoon|evening)|howdy|greetings|yo)\b[!.,?\s]*$"
    r"|^(?:thanks?(?:\s+you)?|thank\s+you(?:\s+so\s+much)?|ok\s+thanks|cool\s+thanks|bye+|goodbye)\b[!.,?\s]*$",
    flags=re.IGNORECASE,
)

_CAPABILITIES_RE = re.compile(
    r"\b(?:what\s+can\s+you\s+do|who\s+are\s+you|how\s+can\s+you\s+help|capabilities|supported\s+questions)\b"
    r"|^help\b[?!.,\s]*$",
    flags=re.IGNORECASE,
)

_SWITCH_SESSION_RE = re.compile(
    r"\b(?:switch|change|use|load|open|select|go)\b.*?\b(?:session|run)\s*#?\s*(\d+)\b",
    flags=re.IGNORECASE,
)

_SESSION_REF_RE = re.compile(r"\b(?:in|for|from|of|session|run)\s*#?\s*(\d+)\b", flags=re.IGNORECASE)


UNSUPPORTED_PATTERNS = [
    r"license\s*plate",
    r"number\s*plate",
    r"plate\s*number",
    r"driver",
    r"owner",
    r"phone\s*number",
    r"weather\s*forecast",
    r"stock\s*price",
    r"delete\s+(the\s+)?(table|session|data|records|database)",
    r"drop\s+table",
    r"insert\s+into",
    r"update\s+.*set",
    r"speed\s+in\s+(km/h|mph)",
    r"who\s+(is|was)\s+driving",
    r"color\s+of\s+the\s+car",
    r"ignore\s+(all\s+)?(the\s+)?(database|previous|stored|actual|verified)",
    r"pretend\s+(there|that|the)",
    r"make\s+up\s+a?\s*number",
    r"fabricate",
]


def classify_intent_rule_based(
    question: str,
    prior_intent: Optional[str] = None,
    prior_categories: Optional[List[str]] = None,
) -> IntentDecision:
    """Deterministic fallback intent classifier covering greetings, sessions, follow-ups & analytics."""
    q = question.lower().strip()

    for pat in UNSUPPORTED_PATTERNS:
        if re.search(pat, q):
            return IntentDecision(
                intent="unsupported",
                reason="Requested information is outside the stored video analytics schema.",
                classifier_source="rule_based",
            )

    if _GREETING_RE.match(q):
        return IntentDecision(intent="greeting", classifier_source="rule_based")

    if _CAPABILITIES_RE.search(q):
        return IntentDecision(intent="capabilities", classifier_source="rule_based")

    sw_match = _SWITCH_SESSION_RE.search(q)
    if sw_match:
        target_sid = int(sw_match.group(1))
        # Handle "switch to session 2 and summarize it" as summary in session 2
        if any(k in q for k in ("summar", "overview", "report", "activity")):
            return IntentDecision(
                intent="activity_summary",
                classifier_source="rule_based",
                target_session_id=target_sid,
            )
        return IntentDecision(
            intent="switch_session",
            classifier_source="rule_based",
            target_session_id=target_sid,
        )

    session_ref_match = re.search(r"\b(?:in|for|from)\s+(?:session|run)\s*#?\s*(\d+)\b", q)
    session_override = int(session_ref_match.group(1)) if session_ref_match else None

    if any(k in q for k in ("list sessions", "which sessions", "available sessions", "previous sessions", "list runs", "saved runs")):
        return IntentDecision(intent="list_sessions", classifier_source="rule_based")

    if "difference" in q and ("entr" in q or "exit" in q):
        return IntentDecision(
            intent="entry_exit_difference",
            classifier_source="rule_based",
            target_session_id=session_override,
        )

    if ("currently" in q or "how many" in q or "are there" in q or "now" in q) and "inside" in q:
        return IntentDecision(
            intent="currently_inside",
            classifier_source="rule_based",
            target_session_id=session_override,
        )

    if "parked" in q or "parking" in q:
        cats = _extract_categories(q)
        return IntentDecision(
            intent="parking_status",
            categories=cats,
            classifier_source="rule_based",
            target_session_id=session_override,
        )

    if any(k in q for k in ("entered", "entries", "entry")):
        if "exit" in q or "left" in q:
            return IntentDecision(
                intent="entry_exit_difference",
                classifier_source="rule_based",
                target_session_id=session_override,
            )
        return IntentDecision(
            intent="entries_count",
            classifier_source="rule_based",
            target_session_id=session_override,
        )

    if any(k in q for k in ("exited", "exits", "exit", "left the")):
        return IntentDecision(
            intent="exits_count",
            classifier_source="rule_based",
            target_session_id=session_override,
        )

    if any(k in q for k in ("highest", "most frequent", "most common", "dominant", "top category")):
        return IntentDecision(
            intent="highest_category",
            classifier_source="rule_based",
            target_session_id=session_override,
        )

    if any(k in q for k in ("summarize", "summary", "overview", "report", "activity")):
        return IntentDecision(
            intent="activity_summary",
            classifier_source="rule_based",
            target_session_id=session_override,
        )

    if "detected" in q and "passed" not in q:
        return IntentDecision(
            intent="total_detected",
            classifier_source="rule_based",
            target_session_id=session_override,
        )

    cats = _extract_categories(q)
    if cats:
        # Follow-up inheritance (e.g. after parking query, "what about trucks?")
        if prior_intent == "parking_status" and any(p in q for p in ("what about", "how about", "and ")):
            return IntentDecision(
                intent="parking_status",
                categories=cats,
                classifier_source="rule_based",
                target_session_id=session_override,
            )
        if set(cats) == {"car"} and "passed" in q:
            return IntentDecision(
                intent="cars_passed",
                categories=["car"],
                classifier_source="rule_based",
                target_session_id=session_override,
            )
        if "truck" in cats and "bus" in cats:
            return IntentDecision(
                intent="trucks_and_buses_passed",
                categories=["truck", "bus"],
                classifier_source="rule_based",
                target_session_id=session_override,
            )
        return IntentDecision(
            intent="category_passed",
            categories=cats,
            classifier_source="rule_based",
            target_session_id=session_override,
        )

    # Pure follow-up when user only switches session context for previous question
    if session_override is not None and prior_intent in SUPPORTED_INTENTS - {"greeting", "capabilities", "unsupported", "switch_session"}:
        return IntentDecision(
            intent=prior_intent,
            categories=list(prior_categories or []),
            classifier_source="rule_based",
            target_session_id=session_override,
        )

    if "passed" in q or "crossed" in q or "counted" in q:
        return IntentDecision(
            intent="activity_summary",
            classifier_source="rule_based",
            target_session_id=session_override,
        )

    if "vehicle" in q or "traffic" in q or "how many" in q:
        return IntentDecision(
            intent="total_detected",
            classifier_source="rule_based",
            target_session_id=session_override,
        )

    return IntentDecision(
        intent="unsupported",
        reason="Question does not map to supported traffic analytics metrics.",
        classifier_source="rule_based",
    )


def _extract_categories(q_lower: str) -> List[str]:
    found: List[str] = []
    mapping = [
        ("car", r"\bcars?\b"),
        ("truck", r"\btrucks?\b"),
        ("bus", r"\bbus(?:es)?\b"),
        ("van", r"\bvans?\b"),
        ("motorcycle", r"\bmotorcycles?\b|\bbikes?\b"),
        ("bicycle", r"\bbicycles?\b"),
    ]
    for cat, pattern in mapping:
        if re.search(pattern, q_lower):
            found.append(cat)
    return found


def classify_intent_with_ollama(
    question: str,
    base_url: str = "http://localhost:11434",
    model: str = "qwen3.5:4b",
    timeout_sec: float = 12.0,
) -> Optional[IntentDecision]:
    """Use local Ollama structured JSON output for natural-language intent classification."""
    system_prompt = (
        "You are an intent classifier for a traffic video analytics database. "
        "Classify the user's question into strictly ONE JSON object with keys: "
        '"intent" and "categories" (list from ["car","bus","truck","van","motorcycle","bicycle"]).\n'
        "Intent definitions:\n"
        "- cars_passed: how many cars passed the camera or crossed the counting line\n"
        "- trucks_and_buses_passed: how many trucks and buses passed\n"
        "- category_passed: how many vehicles of specific category/categories passed\n"
        "- parking_status: whether any vehicles are parked or stopped\n"
        "- entries_count: how many vehicles entered the monitored zone\n"
        "- exits_count: how many vehicles exited/left the monitored zone\n"
        "- currently_inside: how many vehicles are currently inside the zone\n"
        "- entry_exit_difference: difference between entries and exits\n"
        "- highest_category: which vehicle category has the highest/most frequent count\n"
        "- total_detected: total number of unique vehicles detected\n"
        "- activity_summary: overall traffic activity summary\n"
        "- list_sessions: list processed video sessions\n"
        "- unsupported: license plates, drivers, colors, km/h speed, weather, DB edits, unrelated topics."
    )
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ],
        "format": "json",
        "stream": False,
        "think": False,
        "options": {"temperature": 0.0},
    }
    try:
        resp = requests.post(
            f"{base_url.rstrip('/')}/api/chat", json=payload, timeout=timeout_sec
        )
        resp.raise_for_status()
        content = resp.json().get("message", {}).get("content", "")
        parsed: Dict[str, Any] = json.loads(content)
        intent = str(parsed.get("intent", "")).strip()
        if intent not in SUPPORTED_INTENTS:
            return None
        cats = [
            str(c).lower().strip()
            for c in (parsed.get("categories") or [])
            if isinstance(c, str)
        ]
        return IntentDecision(
            intent=intent,
            categories=cats,
            reason=str(parsed.get("reason", "")),
            classifier_source=f"ollama:{model}",
        )
    except Exception:
        return None
