"""Grounded conversational traffic analytics chatbot powered by deterministic DB queries."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import requests

from src.analytics.service import TrafficAnalyticsService
from src.chatbot.grounding import validate_metric_claims
from src.chatbot.intent_router import (
    IntentDecision,
    classify_intent_rule_based,
    classify_intent_with_ollama,
)
from src.chatbot.sql_guard import SQLValidationError, validate_readonly_sql
from src.config import Settings, get_settings
from src.database.repository import TrafficRepository


@dataclass
class ChatbotResponse:
    answer: str
    intent: str
    classifier_source: str
    llm_provider_used: str
    query_results: Dict[str, Any]
    grounded: bool = True
    validation_note: str = ""
    sql_executed: Optional[str] = None


class TrafficChatbot:
    """Answers traffic questions using stored database analytics and LLM synthesis."""

    SUPPORTED_CAPABILITIES_TEXT = (
        "I can answer questions about processed traffic video sessions stored in the database, including:\n"
        "- Vehicles that passed the virtual counting line (total, cars, trucks, buses, vans where supported)\n"
        "- Currently parked or temporarily stopped vehicles in configured parking zones\n"
        "- Vehicle entries, exits, net difference, and vehicles currently inside the monitored zone\n"
        "- Total unique vehicles detected and most frequently observed vehicle category\n"
        "- Overall session activity summaries and listing previously processed sessions"
    )

    def __init__(
        self,
        analytics_service: TrafficAnalyticsService,
        repository: Optional[TrafficRepository] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        self.analytics = analytics_service
        self.repository = repository
        self.settings = settings or get_settings()

    def ask(
        self,
        question: str,
        session_id: Optional[int] = None,
        use_llm: bool = True,
    ) -> ChatbotResponse:
        """Process a user question end-to-end without reprocessing any video."""
        if not question or not question.strip():
            return ChatbotResponse(
                answer="Please enter a question about the processed traffic analytics.",
                intent="unsupported",
                classifier_source="rule_based",
                llm_provider_used="none",
                query_results={},
                grounded=True,
            )

        # 1. Intent identification:
        # Use deterministic rule classifier first for explicit unambiguous domain intents,
        # and invoke Ollama intent classification for paraphrased/ambiguous natural-language queries.
        rule_decision = classify_intent_rule_based(question)
        decision = rule_decision
        if (
            use_llm
            and self.settings.llm_provider == "ollama"
            and rule_decision.intent == "unsupported"
            and not rule_decision.reason.startswith("Requested information is outside")
        ):
            llm_dec = classify_intent_with_ollama(
                question,
                base_url=self.settings.ollama_base_url,
                model=self.settings.ollama_model,
            )
            if llm_dec is not None:
                if not llm_dec.categories and rule_decision.categories:
                    llm_dec.categories = rule_decision.categories
                decision = llm_dec

        # 2. Unsupported question handling
        if decision.intent == "unsupported":
            return ChatbotResponse(
                answer=(
                    "That question is not supported by the stored traffic analytics data. "
                    + self.SUPPORTED_CAPABILITIES_TEXT
                ),
                intent="unsupported",
                classifier_source=decision.classifier_source,
                llm_provider_used="deterministic",
                query_results={"supported": False, "reason": decision.reason},
                grounded=True,
            )

        # 3. Execute deterministic parameterized database query
        if decision.intent == "list_sessions":
            sessions = self.analytics.list_sessions_summary()
            payload = {"available": len(sessions) > 0, "sessions": sessions}
            if not sessions:
                return ChatbotResponse(
                    answer="There are no processed video sessions in the database yet. Process a video first.",
                    intent=decision.intent,
                    classifier_source=decision.classifier_source,
                    llm_provider_used="deterministic",
                    query_results=payload,
                    grounded=True,
                )
            fallback = self._format_deterministic_answer(decision, payload)
            answer, provider, v_note = self._synthesize_with_llm(question, decision, payload, fallback, use_llm)
            return ChatbotResponse(
                answer=answer,
                intent=decision.intent,
                classifier_source=decision.classifier_source,
                llm_provider_used=provider,
                query_results=payload,
                grounded=True,
                validation_note=v_note,
            )

        metrics = self.analytics.get_session_analytics(session_id=session_id)
        if not metrics.get("available"):
            reason = metrics.get("reason", "No processed video session data is available.")
            return ChatbotResponse(
                answer=f"Requested analytics data is unavailable: {reason}",
                intent=decision.intent,
                classifier_source=decision.classifier_source,
                llm_provider_used="deterministic",
                query_results=metrics,
                grounded=True,
            )

        scoped_payload = self._extract_scoped_payload(decision, metrics)
        fallback_answer = self._format_deterministic_answer(decision, scoped_payload)
        answer, provider, v_note = self._synthesize_with_llm(
            question, decision, scoped_payload, fallback_answer, use_llm
        )
        return ChatbotResponse(
            answer=answer,
            intent=decision.intent,
            classifier_source=decision.classifier_source,
            llm_provider_used=provider,
            query_results=scoped_payload,
            grounded=True,
            validation_note=v_note,
        )

    def run_safe_sql(self, raw_sql: str) -> List[Dict[str, Any]]:
        """Public wrapper demonstrating strictly validated read-only SQL execution."""
        if self.repository is None:
            raise RuntimeError("Repository is not configured for SQL fallback")
        if not self.settings.chatbot_allow_sql_fallback:
            raise SQLValidationError("SQL fallback is disabled by configuration")
        safe_sql = validate_readonly_sql(raw_sql, max_rows=self.settings.chatbot_max_sql_rows)
        return self.repository.execute_readonly_sql(
            safe_sql, max_rows=self.settings.chatbot_max_sql_rows
        )

    @staticmethod
    def _extract_scoped_payload(decision: IntentDecision, m: Dict[str, Any]) -> Dict[str, Any]:
        base = {
            "session_id": m["session_id"],
            "session_name": m["session_name"],
            "class_mapping_mode": m["class_mapping_mode"],
            "supports_van_class": m["supports_van_class"],
        }
        if decision.intent == "cars_passed":
            return {**base, "cars_passed": m["cars_passed"], "total_vehicles_passed": m["total_vehicles_passed"]}
        if decision.intent == "trucks_and_buses_passed":
            return {
                **base,
                "trucks_passed": m["trucks_passed"],
                "buses_passed": m["buses_passed"],
                "combined_trucks_and_buses": m["trucks_passed"] + m["buses_passed"],
            }
        if decision.intent == "category_passed":
            counts = {c: m["passed_by_category"].get(c, 0) for c in decision.categories}
            extra = {"van_note": m["van_note"]} if "van" in decision.categories and not m["supports_van_class"] else {}
            return {**base, "requested_categories": counts, "total_vehicles_passed": m["total_vehicles_passed"], **extra}
        if decision.intent == "parking_status":
            cats = decision.categories
            parked_list = m["currently_parked_vehicles"]
            if cats:
                filtered = [v for v in parked_list if v["category"] in cats]
                return {
                    **base,
                    "filtered_categories": cats,
                    "currently_parked_count": len(filtered),
                    "currently_parked_vehicles": filtered,
                    "total_currently_parked": m["currently_parked_count"],
                    "temporarily_stopped_count": m["temporarily_stopped_count"],
                }
            return {
                **base,
                "currently_parked_count": m["currently_parked_count"],
                "currently_parked_by_category": m["currently_parked_by_category"],
                "currently_parked_vehicles": parked_list,
                "temporarily_stopped_count": m["temporarily_stopped_count"],
            }
        if decision.intent == "entries_count":
            return {**base, "total_entries": m["total_entries"]}
        if decision.intent == "exits_count":
            return {**base, "total_exits": m["total_exits"]}
        if decision.intent == "currently_inside":
            return {
                **base,
                "vehicles_currently_inside": m["vehicles_currently_inside"],
                "total_entries": m["total_entries"],
                "total_exits": m["total_exits"],
            }
        if decision.intent == "entry_exit_difference":
            return {
                **base,
                "total_entries": m["total_entries"],
                "total_exits": m["total_exits"],
                "entry_exit_difference": m["entry_exit_difference"],
                "vehicles_currently_inside": m["vehicles_currently_inside"],
            }
        if decision.intent == "highest_category":
            return {
                **base,
                "most_frequent_detected_category": m["most_frequent_detected_category"],
                "most_frequent_detected_count": m["most_frequent_detected_count"],
                "most_frequent_passed_category": m["most_frequent_passed_category"],
                "most_frequent_passed_count": m["most_frequent_passed_count"],
                "detected_by_category": m["detected_by_category"],
                "passed_by_category": m["passed_by_category"],
            }
        if decision.intent == "total_detected":
            return {
                **base,
                "total_vehicles_detected": m["total_vehicles_detected"],
                "total_frame_detections": m["total_frame_detections"],
                "detected_by_category": m["detected_by_category"],
            }
        return m

    @staticmethod
    def _format_deterministic_answer(decision: IntentDecision, p: Dict[str, Any]) -> str:
        intent = decision.intent
        sid = p.get("session_id")
        if intent == "list_sessions":
            sessions = p.get("sessions", [])
            lines = [f"Found {len(sessions)} processed session(s):"]
            for s in sessions[:10]:
                lines.append(
                    f"- Session {s['session_id']} ({s['session_name']}): status={s['status']}, frames={s['processed_frames']}"
                )
            return "\n".join(lines)
        if intent == "cars_passed":
            return f"In session {sid}, {p['cars_passed']} car(s) passed the counting line (out of {p['total_vehicles_passed']} total vehicles passed)."
        if intent == "trucks_and_buses_passed":
            return (
                f"In session {sid}, {p['trucks_passed']} truck(s) and {p['buses_passed']} bus(es) "
                f"passed the counting line (combined: {p['combined_trucks_and_buses']})."
            )
        if intent == "category_passed":
            parts = [f"{cnt} {cat}(s)" for cat, cnt in p["requested_categories"].items()]
            msg = f"In session {sid}, vehicles passing the counting line: {', '.join(parts)}."
            if p.get("van_note"):
                msg += f" Note: {p['van_note']}"
            return msg
        if intent == "parking_status":
            cnt = p["currently_parked_count"]
            if cnt == 0:
                return (
                    f"No vehicles are currently classified as potentially parked in session {sid} "
                    f"(temporarily stopped: {p['temporarily_stopped_count']})."
                )
            details = ", ".join(
                f"ID {v['track_id']} ({v['category']}, {v['stationary_duration_sec']}s)"
                for v in p["currently_parked_vehicles"]
            )
            return f"In session {sid}, {cnt} vehicle(s) are currently potentially parked: {details}."
        if intent == "entries_count":
            return f"In session {sid}, {p['total_entries']} vehicle entry event(s) were recorded."
        if intent == "exits_count":
            return f"In session {sid}, {p['total_exits']} vehicle exit event(s) were recorded."
        if intent == "currently_inside":
            return (
                f"In session {sid}, {p['vehicles_currently_inside']} vehicle(s) are currently inside "
                f"the monitored region ({p['total_entries']} entries, {p['total_exits']} exits)."
            )
        if intent == "entry_exit_difference":
            return (
                f"In session {sid}, total entries = {p['total_entries']}, total exits = {p['total_exits']}, "
                f"and the net difference (entries - exits) is {p['entry_exit_difference']}."
            )
        if intent == "highest_category":
            det_cat = p["most_frequent_detected_category"] or "none"
            det_cnt = p["most_frequent_detected_count"]
            pas_cat = p["most_frequent_passed_category"] or "none"
            pas_cnt = p["most_frequent_passed_count"]
            return (
                f"In session {sid}, the most frequently detected category is '{det_cat}' ({det_cnt} unique vehicles), "
                f"and the highest category passing the counting line is '{pas_cat}' ({pas_cnt})."
            )
        if intent == "total_detected":
            return (
                f"In session {sid}, {p['total_vehicles_detected']} unique vehicles were detected and tracked "
                f"({p['total_frame_detections']} frame-level detections). Breakdown: {p['detected_by_category']}."
            )
        # activity_summary
        return (
            f"Session {sid} ({p['session_name']}) summary: {p['total_vehicles_detected']} unique vehicles detected, "
            f"{p['total_vehicles_passed']} passed the counting line (cars={p['cars_passed']}, "
            f"trucks={p['trucks_passed']}, buses={p['buses_passed']}), "
            f"{p['total_entries']} entries, {p['total_exits']} exits, "
            f"{p['vehicles_currently_inside']} currently inside, and "
            f"{p['currently_parked_count']} currently potentially parked."
        )

    def _synthesize_with_llm(
        self,
        question: str,
        decision: IntentDecision,
        payload: Dict[str, Any],
        fallback_answer: str,
        use_llm: bool,
    ) -> tuple[str, str, str]:
        if not use_llm or self.settings.llm_provider != "ollama":
            return fallback_answer, "deterministic", "deterministic_mode"

        system_prompt = (
            "You are a factual traffic analytics assistant. Answer the user's question in a clear, "
            "complete sentence using ONLY the verified JSON database results below. Never invent, "
            "estimate, swap, or alter any numbers, percentages, or units. Note that "
            "'total_vehicles_detected' is unique tracked vehicles, 'total_frame_detections' is "
            "frame-level bounding boxes (not frames), and 'processed_frames' is video frames."
        )
        user_msg = (
            f"Question: {question}\n"
            f"Intent: {decision.intent}\n"
            f"Verified Database Results (JSON):\n{json.dumps(payload, indent=2)}"
        )
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
        ]

        last_err = ""
        for attempt in range(2):
            req_payload = {
                "model": self.settings.ollama_model,
                "messages": messages,
                "stream": False,
                "think": False,
                "options": {"temperature": 0.0},
            }
            try:
                resp = requests.post(
                    f"{self.settings.ollama_base_url.rstrip('/')}/api/chat",
                    json=req_payload,
                    timeout=15.0,
                )
                resp.raise_for_status()
                llm_text = resp.json().get("message", {}).get("content", "").strip()
                if not llm_text:
                    last_err = "Empty LLM response"
                    continue

                check = validate_metric_claims(llm_text, decision.intent, payload)
                if check.is_valid:
                    note = "validated" if attempt == 0 else "validated_after_regeneration"
                    return llm_text, f"ollama:{self.settings.ollama_model}", note

                last_err = check.reason
                messages.append({"role": "assistant", "content": llm_text})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Correction required ({check.reason}). Regenerate using exact "
                            "metric-to-value associations from the JSON only."
                        ),
                    }
                )
            except Exception as exc:
                return fallback_answer, "deterministic_fallback", f"llm_unavailable:{type(exc).__name__}"

        return fallback_answer, "deterministic_guard_override", last_err

    @staticmethod
    def _numbers_are_grounded(text: str, payload: Dict[str, Any]) -> bool:
        """Backward-compatible helper delegating to metric-aware grounding validator."""
        return validate_metric_claims(text, "activity_summary", payload).is_valid
