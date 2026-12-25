"""Grounded conversational traffic analytics chatbot powered by deterministic DB queries."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import requests

from src.analytics.service import TrafficAnalyticsService
from src.chatbot.grounding import validate_metric_claims
from src.chatbot.intent_router import IntentDecision
from src.chatbot.langgraph_agent import TrafficLangGraphAgent
from src.chatbot.sql_guard import SQLValidationError, validate_readonly_sql
from src.chatbot.tools import AVAILABLE_CHATBOT_TOOLS, scope_metrics_for_intent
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
    tools_called: List[str] = field(default_factory=list)
    active_session_id: Optional[int] = None
    thread_id: str = "default"


class TrafficChatbot:
    """Conversational LangGraph traffic assistant grounded in deterministic SQLite analytics."""

    SUPPORTED_CAPABILITIES_TEXT = (
        "I can answer questions about processed traffic video sessions stored in the database, including:\n"
        "- Vehicles that passed the virtual counting line (total, cars, trucks, buses, vans where supported)\n"
        "- Currently parked or temporarily stopped vehicles in configured parking zones\n"
        "- Vehicle entries, exits, net difference, and vehicles currently inside the monitored zone\n"
        "- Total unique vehicles detected and most frequently observed vehicle category\n"
        "- Overall session activity summaries, listing saved sessions, and switching active sessions\n"
        "- Conversational follow-ups (e.g., 'what about trucks?' or 'in session 2')"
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
        self.agent = TrafficLangGraphAgent(
            analytics_service=analytics_service,
            repository=repository,
            settings=self.settings,
            capabilities_text=self.SUPPORTED_CAPABILITIES_TEXT,
            format_answer_fn=self._format_deterministic_answer,
            synthesize_fn=self._synthesize_with_llm,
        )

    def ask(
        self,
        question: str,
        session_id: Optional[int] = None,
        use_llm: bool = True,
        thread_id: str = "default",
    ) -> ChatbotResponse:
        """Process a user question inside a stateful LangGraph thread without reprocessing video."""
        final_state = self.agent.invoke(
            question=question,
            session_id=session_id,
            use_llm=use_llm,
            thread_id=thread_id,
        )
        return ChatbotResponse(
            answer=str(final_state.get("answer", "")),
            intent=str(final_state.get("intent", "unsupported")),
            classifier_source=str(final_state.get("classifier_source", "rule_based")),
            llm_provider_used=str(final_state.get("llm_provider_used", "deterministic")),
            query_results=dict(final_state.get("tool_payload") or {}),
            grounded=bool(final_state.get("grounded", True)),
            validation_note=str(final_state.get("validation_note", "")),
            sql_executed=final_state.get("sql_executed"),
            tools_called=list(final_state.get("tools_called") or []),
            active_session_id=final_state.get("active_session_id"),
            thread_id=str(thread_id or "default"),
        )

    def get_history(self, thread_id: str = "default") -> List[Dict[str, str]]:
        """Return multi-turn conversation history for thread_id."""
        return self.agent.get_history(thread_id=thread_id)

    @staticmethod
    def list_available_tools() -> tuple[str, ...]:
        """Return names of all LangGraph @tool functions registered on the agent."""
        return AVAILABLE_CHATBOT_TOOLS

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
        return scope_metrics_for_intent(decision.intent, decision.categories, m)

    @staticmethod
    def _format_deterministic_answer(decision: IntentDecision, p: Dict[str, Any]) -> str:
        intent = decision.intent
        sid = p.get("session_id")
        if intent == "list_sessions":
            sessions = p.get("sessions", [])
            preview = ", ".join(
                f"Session {s['session_id']} ({s['session_name']}, {s['processed_frames']}f)"
                for s in sessions[:5]
            )
            extra = f" (+{len(sessions) - 5} more)" if len(sessions) > 5 else ""
            return f"Sure! I found {len(sessions)} saved session(s): {preview}{extra}."
        if intent == "cars_passed":
            return f"In session {sid}, {p['cars_passed']} car(s) passed the counting line out of {p['total_vehicles_passed']} total vehicles."
        if intent == "trucks_and_buses_passed":
            return (
                f"In session {sid}, {p['trucks_passed']} truck(s) and {p['buses_passed']} bus(es) "
                f"passed the line ({p['combined_trucks_and_buses']} combined)."
            )
        if intent == "category_passed":
            parts = [f"{cnt} {cat}(s)" for cat, cnt in p["requested_categories"].items()]
            msg = f"In session {sid}, {', '.join(parts)} passed the counting line."
            if p.get("van_note"):
                msg += f" ({p['van_note']})"
            return msg
        if intent == "parking_status":
            cnt = p["currently_parked_count"]
            if cnt == 0:
                return (
                    f"No vehicles are currently parked in session {sid} "
                    f"(temporarily stopped: {p['temporarily_stopped_count']})."
                )
            details = ", ".join(
                f"ID {v['track_id']} ({v['category']}, {v['stationary_duration_sec']}s)"
                for v in p["currently_parked_vehicles"]
            )
            return f"Yes, {cnt} vehicle(s) are currently parked in session {sid}: {details}."
        if intent == "entries_count":
            return f"In session {sid}, {p['total_entries']} vehicle(s) entered the monitored area."
        if intent == "exits_count":
            return f"In session {sid}, {p['total_exits']} vehicle(s) exited the monitored area."
        if intent == "currently_inside":
            return (
                f"In session {sid}, {p['vehicles_currently_inside']} vehicle(s) are currently inside "
                f"({p['total_entries']} entries, {p['total_exits']} exits)."
            )
        if intent == "entry_exit_difference":
            return (
                f"In session {sid}, entries = {p['total_entries']} and exits = {p['total_exits']}, "
                f"making the difference {p['entry_exit_difference']}."
            )
        if intent == "highest_category":
            det_cat = p["most_frequent_detected_category"] or "none"
            det_cnt = p["most_frequent_detected_count"]
            pas_cat = p["most_frequent_passed_category"] or "none"
            pas_cnt = p["most_frequent_passed_count"]
            return (
                f"In session {sid}, the top detected category is '{det_cat}' ({det_cnt} vehicles), "
                f"and the top category passing the line is '{pas_cat}' ({pas_cnt})."
            )
        if intent == "total_detected":
            return (
                f"In session {sid}, {p['total_vehicles_detected']} unique vehicles were detected "
                f"({p['total_frame_detections']} frame-level detections): {p['detected_by_category']}."
            )
        # activity_summary
        return (
            f"Session {sid} summary: {p['total_vehicles_detected']} unique vehicles detected, "
            f"{p['total_vehicles_passed']} passed (cars={p['cars_passed']}, trucks={p['trucks_passed']}, buses={p['buses_passed']}), "
            f"{p['total_entries']} entered, {p['total_exits']} exited, "
            f"{p['vehicles_currently_inside']} inside, and {p['currently_parked_count']} parked."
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
            "You are a warm, friendly, helpful traffic analytics assistant. Reply in 1 to 2 short, "
            "precise sentences using a pleasant conversational tone and ONLY the verified JSON numbers below. "
            "Do not use bullet lists, long explanations, or emojis. Never invent, swap, estimate, or alter any "
            "numbers, percentages, or units. Keep metric terms accurate: 'total_vehicles_detected' means unique "
            "tracked vehicles, 'total_frame_detections' means frame-level detections (not video frames), and "
            "'processed_frames' means video frames."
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
