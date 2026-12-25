"""Stateful LangGraph conversational workflow for traffic analytics."""

from __future__ import annotations

from typing import Annotated, Any, Callable, Dict, List, Optional, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from src.analytics.service import TrafficAnalyticsService
from src.chatbot.intent_router import (
    IntentDecision,
    classify_intent_rule_based,
    classify_intent_with_ollama,
)
from src.chatbot.tools import build_chatbot_tools
from src.config import Settings, get_settings
from src.database.repository import TrafficRepository


class ChatGraphState(TypedDict):
    """Per-thread conversational state persisted by LangGraph MemorySaver."""

    messages: Annotated[List[AnyMessage], add_messages]
    question: str
    use_llm: bool
    active_session_id: Optional[int]
    intent: str
    categories: List[str]
    target_session_id: Optional[int]
    classifier_source: str
    reason: str
    tools_called: List[str]
    tool_payload: Dict[str, Any]
    sql_executed: Optional[str]
    answer: str
    llm_provider_used: str
    grounded: bool
    validation_note: str
    prior_intent: Optional[str]
    prior_categories: List[str]


_INTENT_TO_TOOL = {
    "cars_passed": "get_counting_metrics_tool",
    "trucks_and_buses_passed": "get_counting_metrics_tool",
    "category_passed": "get_counting_metrics_tool",
    "parking_status": "get_parking_status_tool",
    "entries_count": "get_zone_flow_metrics_tool",
    "exits_count": "get_zone_flow_metrics_tool",
    "currently_inside": "get_zone_flow_metrics_tool",
    "entry_exit_difference": "get_zone_flow_metrics_tool",
    "highest_category": "get_vehicle_summary_tool",
    "total_detected": "get_vehicle_summary_tool",
    "activity_summary": "get_vehicle_summary_tool",
    "list_sessions": "list_sessions_tool",
    "switch_session": "switch_active_session_tool",
}


class TrafficLangGraphAgent:
    """Compiles and runs a stateful LangGraph agent with @tool execution and MemorySaver."""

    def __init__(
        self,
        analytics_service: TrafficAnalyticsService,
        repository: Optional[TrafficRepository] = None,
        settings: Optional[Settings] = None,
        capabilities_text: str = "",
        format_answer_fn: Optional[Callable[[IntentDecision, Dict[str, Any]], str]] = None,
        synthesize_fn: Optional[
            Callable[[str, IntentDecision, Dict[str, Any], str, bool], tuple[str, str, str]]
        ] = None,
    ) -> None:
        self.analytics = analytics_service
        self.repository = repository
        self.settings = settings or get_settings()
        self.capabilities_text = capabilities_text
        self._format_answer_fn = format_answer_fn
        self._synthesize_fn = synthesize_fn
        self.tools = build_chatbot_tools(
            analytics_service=analytics_service,
            repository=repository,
            settings=self.settings,
        )
        self.checkpointer = MemorySaver()
        self.graph = self._compile_graph()

    def _compile_graph(self):
        builder = StateGraph(ChatGraphState)
        builder.add_node("understand", self._understand_node)
        builder.add_node("smalltalk", self._smalltalk_node)
        builder.add_node("unsupported", self._unsupported_node)
        builder.add_node("tool_exec", self._tool_exec_node)
        builder.add_node("synthesize_and_guard", self._synthesize_and_guard_node)

        builder.add_edge(START, "understand")
        builder.add_conditional_edges(
            "understand",
            self._route_after_understand,
            {
                "smalltalk": "smalltalk",
                "unsupported": "unsupported",
                "tool_exec": "tool_exec",
            },
        )
        builder.add_edge("smalltalk", END)
        builder.add_edge("unsupported", END)
        builder.add_edge("tool_exec", "synthesize_and_guard")
        builder.add_edge("synthesize_and_guard", END)
        return builder.compile(checkpointer=self.checkpointer)

    def _understand_node(self, state: ChatGraphState) -> Dict[str, Any]:
        question = (state.get("question") or "").strip()
        use_llm = bool(state.get("use_llm", True))
        prior_intent = state.get("prior_intent")
        prior_categories = list(state.get("prior_categories") or [])

        if not question:
            return {
                "intent": "unsupported",
                "categories": [],
                "target_session_id": None,
                "classifier_source": "rule_based",
                "reason": "Empty user question.",
                "tools_called": [],
                "sql_executed": None,
            }

        rule_decision = classify_intent_rule_based(
            question,
            prior_intent=prior_intent,
            prior_categories=prior_categories,
        )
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

        next_sid = state.get("active_session_id")
        if decision.target_session_id is not None and decision.intent != "switch_session":
            next_sid = decision.target_session_id

        return {
            "messages": [HumanMessage(content=question)],
            "intent": decision.intent,
            "categories": list(decision.categories),
            "target_session_id": decision.target_session_id,
            "active_session_id": next_sid,
            "classifier_source": decision.classifier_source,
            "reason": decision.reason,
            "tools_called": [],
            "sql_executed": None,
        }

    @staticmethod
    def _route_after_understand(state: ChatGraphState) -> str:
        intent = state.get("intent", "unsupported")
        if intent in ("greeting", "capabilities"):
            return "smalltalk"
        if intent == "unsupported":
            return "unsupported"
        return "tool_exec"

    def _smalltalk_node(self, state: ChatGraphState) -> Dict[str, Any]:
        intent = state.get("intent", "greeting")
        q_low = (state.get("question") or "").lower().strip()
        sid = state.get("active_session_id")
        if sid is None:
            sid = self.analytics.get_latest_session_id()

        if intent == "capabilities":
            session_ctx = (
                f"Active Session: #{sid}.\n\n"
                if sid is not None
                else "No processed video session selected yet.\n\n"
            )
            ans = session_ctx + self.capabilities_text
        elif "thank" in q_low:
            ans = "You're very welcome! Happy to help whenever you want to check another metric."
        elif "bye" in q_low:
            ans = "Take care! Your traffic analytics history is saved whenever you'd like to return."
        else:
            sess_hint = f" on Session #{sid}" if sid is not None else ""
            ans = (
                f"Hello! Great to chat with you{sess_hint}. "
                "Feel free to ask me about vehicles passing the line, parked cars, entries and exits, or a quick summary."
            )

        return {
            "messages": [AIMessage(content=ans)],
            "answer": ans,
            "llm_provider_used": "conversational",
            "tool_payload": {"conversational": True, "active_session_id": sid},
            "tools_called": [],
            "grounded": True,
            "validation_note": "conversational_reply",
        }

    def _unsupported_node(self, state: ChatGraphState) -> Dict[str, Any]:
        q = (state.get("question") or "").strip()
        if not q:
            ans = "Please enter a question about the processed traffic analytics."
            payload: Dict[str, Any] = {}
        else:
            ans = (
                "That question is not supported by the stored traffic analytics data. "
                + self.capabilities_text
            )
            payload = {"supported": False, "reason": state.get("reason", "")}
        return {
            "messages": [AIMessage(content=ans)],
            "answer": ans,
            "llm_provider_used": "deterministic",
            "tool_payload": payload,
            "tools_called": [],
            "grounded": True,
            "validation_note": "unsupported_handled",
        }

    def _tool_exec_node(self, state: ChatGraphState) -> Dict[str, Any]:
        intent = state["intent"]
        cats = list(state.get("categories") or [])
        sid = state.get("active_session_id")
        target_sid = state.get("target_session_id")
        tool_name = _INTENT_TO_TOOL.get(intent, "get_vehicle_summary_tool")
        tool_fn = self.tools[tool_name]

        if tool_name == "get_counting_metrics_tool":
            payload = tool_fn.invoke({"session_id": sid, "categories": cats, "intent": intent})
        elif tool_name == "get_parking_status_tool":
            payload = tool_fn.invoke({"session_id": sid, "categories": cats})
        elif tool_name == "get_zone_flow_metrics_tool":
            payload = tool_fn.invoke({"session_id": sid, "intent": intent})
        elif tool_name == "get_vehicle_summary_tool":
            payload = tool_fn.invoke({"session_id": sid, "intent": intent})
        elif tool_name == "list_sessions_tool":
            payload = tool_fn.invoke({})
        elif tool_name == "switch_active_session_tool":
            payload = tool_fn.invoke({"target_session_id": int(target_sid or 0)})
            if payload.get("switched"):
                sid = int(payload["session_id"])
        else:
            payload = self.tools["get_vehicle_summary_tool"].invoke(
                {"session_id": sid, "intent": "activity_summary"}
            )
            tool_name = "get_vehicle_summary_tool"

        return {
            "active_session_id": sid,
            "tools_called": [tool_name],
            "tool_payload": payload,
        }

    def _synthesize_and_guard_node(self, state: ChatGraphState) -> Dict[str, Any]:
        intent = state["intent"]
        cats = list(state.get("categories") or [])
        payload = dict(state.get("tool_payload") or {})
        question = state["question"]
        use_llm = bool(state.get("use_llm", True))
        decision = IntentDecision(
            intent=intent,
            categories=cats,
            reason=state.get("reason", ""),
            classifier_source=state.get("classifier_source", "rule_based"),
            target_session_id=state.get("target_session_id"),
        )

        if intent == "switch_session":
            if payload.get("switched"):
                ans = (
                    f"Switched active context to Session #{payload['session_id']} "
                    f"({payload.get('session_name', '')}). What would you like to inspect?"
                )
            else:
                ans = f"Could not switch session: {payload.get('reason', 'Session not found.')}"
            return {
                "messages": [AIMessage(content=ans)],
                "answer": ans,
                "llm_provider_used": "deterministic",
                "grounded": True,
                "validation_note": "session_switch",
                "prior_intent": state.get("prior_intent"),
                "prior_categories": list(state.get("prior_categories") or []),
            }

        if not payload.get("available"):
            if intent == "list_sessions":
                ans = "There are no processed video sessions in the database yet. Process a video first."
            else:
                reason = payload.get("reason", "No processed video session data is available.")
                ans = f"Requested analytics data is unavailable: {reason}"
            return {
                "messages": [AIMessage(content=ans)],
                "answer": ans,
                "llm_provider_used": "deterministic",
                "grounded": True,
                "validation_note": "data_unavailable",
            }

        assert self._format_answer_fn is not None and self._synthesize_fn is not None
        fallback = self._format_answer_fn(decision, payload)
        answer, provider, v_note = self._synthesize_fn(
            question, decision, payload, fallback, use_llm
        )
        return {
            "messages": [AIMessage(content=answer)],
            "answer": answer,
            "llm_provider_used": provider,
            "grounded": True,
            "validation_note": v_note,
            "prior_intent": intent,
            "prior_categories": cats,
        }

    def invoke(
        self,
        question: str,
        session_id: Optional[int] = None,
        use_llm: bool = True,
        thread_id: str = "default",
    ) -> ChatGraphState:
        """Execute one conversational turn inside a persistent LangGraph thread."""
        config = {"configurable": {"thread_id": str(thread_id or "default")}}
        init_input: Dict[str, Any] = {
            "question": question,
            "use_llm": bool(use_llm),
        }
        if session_id is not None:
            init_input["active_session_id"] = session_id
        return self.graph.invoke(init_input, config=config)

    def get_history(self, thread_id: str = "default") -> List[Dict[str, str]]:
        """Return serialized user/assistant message turns stored for thread_id."""
        config = {"configurable": {"thread_id": str(thread_id or "default")}}
        snap = self.graph.get_state(config)
        msgs = (snap.values or {}).get("messages", []) if snap and snap.values else []
        out: List[Dict[str, str]] = []
        for m in msgs:
            role = "user" if isinstance(m, HumanMessage) else "assistant"
            out.append({"role": role, "content": str(m.content)})
        return out
