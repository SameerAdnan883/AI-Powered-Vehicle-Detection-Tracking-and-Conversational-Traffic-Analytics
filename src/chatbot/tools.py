"""LangGraph @tool definitions for database-grounded traffic analytics and session control."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from langchain_core.tools import tool

from src.analytics.service import TrafficAnalyticsService
from src.chatbot.sql_guard import SQLValidationError, validate_readonly_sql
from src.config import Settings, get_settings
from src.database.repository import TrafficRepository


@dataclass
class ChatbotToolchainDeps:
    """Dependencies injected into the LangGraph tool factory."""

    analytics: TrafficAnalyticsService
    repository: Optional[TrafficRepository]
    settings: Settings


def _base_meta(m: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "session_id": m["session_id"],
        "session_name": m["session_name"],
        "class_mapping_mode": m["class_mapping_mode"],
        "supports_van_class": m["supports_van_class"],
    }


def scope_metrics_for_intent(
    intent: str,
    categories: List[str],
    m: Dict[str, Any],
) -> Dict[str, Any]:
    """Return tightly scoped metric dictionary for grounding validation."""
    if not m.get("available"):
        return m

    base = _base_meta(m)
    if intent == "cars_passed":
        return {
            **base,
            "cars_passed": m["cars_passed"],
            "total_vehicles_passed": m["total_vehicles_passed"],
        }
    if intent == "trucks_and_buses_passed":
        return {
            **base,
            "trucks_passed": m["trucks_passed"],
            "buses_passed": m["buses_passed"],
            "combined_trucks_and_buses": m["trucks_passed"] + m["buses_passed"],
        }
    if intent == "category_passed":
        counts = {c: m["passed_by_category"].get(c, 0) for c in categories}
        extra = (
            {"van_note": m["van_note"]}
            if "van" in categories and not m["supports_van_class"]
            else {}
        )
        return {
            **base,
            "requested_categories": counts,
            "total_vehicles_passed": m["total_vehicles_passed"],
            **extra,
        }
    if intent == "parking_status":
        parked_list = m["currently_parked_vehicles"]
        if categories:
            filtered = [v for v in parked_list if v["category"] in categories]
            return {
                **base,
                "filtered_categories": categories,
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
    if intent == "entries_count":
        return {**base, "total_entries": m["total_entries"]}
    if intent == "exits_count":
        return {**base, "total_exits": m["total_exits"]}
    if intent == "currently_inside":
        return {
            **base,
            "vehicles_currently_inside": m["vehicles_currently_inside"],
            "total_entries": m["total_entries"],
            "total_exits": m["total_exits"],
        }
    if intent == "entry_exit_difference":
        return {
            **base,
            "total_entries": m["total_entries"],
            "total_exits": m["total_exits"],
            "entry_exit_difference": m["entry_exit_difference"],
            "vehicles_currently_inside": m["vehicles_currently_inside"],
        }
    if intent == "highest_category":
        return {
            **base,
            "most_frequent_detected_category": m["most_frequent_detected_category"],
            "most_frequent_detected_count": m["most_frequent_detected_count"],
            "most_frequent_passed_category": m["most_frequent_passed_category"],
            "most_frequent_passed_count": m["most_frequent_passed_count"],
            "detected_by_category": m["detected_by_category"],
            "passed_by_category": m["passed_by_category"],
        }
    if intent == "total_detected":
        return {
            **base,
            "total_vehicles_detected": m["total_vehicles_detected"],
            "total_frame_detections": m["total_frame_detections"],
            "detected_by_category": m["detected_by_category"],
        }
    return m


def build_chatbot_tools(
    analytics_service: TrafficAnalyticsService,
    repository: Optional[TrafficRepository] = None,
    settings: Optional[Settings] = None,
) -> Dict[str, Any]:
    """Build the suite of LangGraph @tool callables bound to the database services."""
    cfg = settings or get_settings()

    @tool
    def get_counting_metrics_tool(
        session_id: Optional[int] = None,
        categories: Optional[List[str]] = None,
        intent: str = "cars_passed",
    ) -> Dict[str, Any]:
        """Retrieve directional line-crossing counts (cars, trucks, buses, custom categories) from SQLite."""
        metrics = analytics_service.get_session_analytics(session_id=session_id)
        if not metrics.get("available"):
            return metrics
        cats = [c.lower().strip() for c in (categories or []) if c]
        return {"available": True, **scope_metrics_for_intent(intent, cats, metrics)}

    @tool
    def get_parking_status_tool(
        session_id: Optional[int] = None,
        categories: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Retrieve currently parked or temporarily stopped vehicle counts and dwell durations per zone."""
        metrics = analytics_service.get_session_analytics(session_id=session_id)
        if not metrics.get("available"):
            return metrics
        cats = [c.lower().strip() for c in (categories or []) if c]
        return {
            "available": True,
            **scope_metrics_for_intent("parking_status", cats, metrics),
        }

    @tool
    def get_zone_flow_metrics_tool(
        session_id: Optional[int] = None,
        intent: str = "entry_exit_difference",
    ) -> Dict[str, Any]:
        """Retrieve monitored-zone entries, exits, net difference, and vehicles currently inside."""
        metrics = analytics_service.get_session_analytics(session_id=session_id)
        if not metrics.get("available"):
            return metrics
        return {"available": True, **scope_metrics_for_intent(intent, [], metrics)}

    @tool
    def get_vehicle_summary_tool(
        session_id: Optional[int] = None,
        intent: str = "activity_summary",
    ) -> Dict[str, Any]:
        """Retrieve unique detected vehicles, highest category, and complete session activity summary."""
        metrics = analytics_service.get_session_analytics(session_id=session_id)
        if not metrics.get("available"):
            return metrics
        return {"available": True, **scope_metrics_for_intent(intent, [], metrics)}

    @tool
    def list_sessions_tool() -> Dict[str, Any]:
        """List all processed video and live camera sessions stored in SQLite."""
        sessions = analytics_service.list_sessions_summary()
        return {"available": len(sessions) > 0, "sessions": sessions}

    @tool
    def switch_active_session_tool(target_session_id: int) -> Dict[str, Any]:
        """Switch the active conversation context to a specific stored database session ID."""
        metrics = analytics_service.get_session_analytics(session_id=int(target_session_id))
        if not metrics.get("available"):
            return {
                "available": False,
                "switched": False,
                "reason": metrics.get("reason", f"Session {target_session_id} not found."),
                "sessions": analytics_service.list_sessions_summary(),
            }
        return {
            "available": True,
            "switched": True,
            "session_id": int(target_session_id),
            **metrics,
        }

    @tool
    def run_safe_readonly_sql_tool(sql_query: str) -> Dict[str, Any]:
        """Execute a strictly validated read-only SELECT query against the SQLite analytics database."""
        if repository is None:
            return {"available": False, "error": "Repository is not configured for SQL fallback."}
        if not cfg.chatbot_allow_sql_fallback:
            return {"available": False, "error": "SQL fallback is disabled by configuration."}
        try:
            safe_sql = validate_readonly_sql(
                sql_query, max_rows=cfg.chatbot_max_sql_rows
            )
            rows = repository.execute_readonly_sql(
                safe_sql, max_rows=cfg.chatbot_max_sql_rows
            )
            return {
                "available": True,
                "sql_executed": safe_sql,
                "row_count": len(rows),
                "rows": rows,
            }
        except SQLValidationError as exc:
            return {"available": False, "error": str(exc)}

    return {
        "get_counting_metrics_tool": get_counting_metrics_tool,
        "get_parking_status_tool": get_parking_status_tool,
        "get_zone_flow_metrics_tool": get_zone_flow_metrics_tool,
        "get_vehicle_summary_tool": get_vehicle_summary_tool,
        "list_sessions_tool": list_sessions_tool,
        "switch_active_session_tool": switch_active_session_tool,
        "run_safe_readonly_sql_tool": run_safe_readonly_sql_tool,
    }


AVAILABLE_CHATBOT_TOOLS = (
    "get_counting_metrics_tool",
    "get_parking_status_tool",
    "get_zone_flow_metrics_tool",
    "get_vehicle_summary_tool",
    "list_sessions_tool",
    "switch_active_session_tool",
    "run_safe_readonly_sql_tool",
)
