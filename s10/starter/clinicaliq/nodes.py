"""
clinicaliq/nodes.py  (starter)
--------------------------------
Session 10: Supervisor + Specialist Agents.

Split the single respond() node from S09 into two specialist subgraphs:
  - Doctors Agent  -- uses MCP query_doctors tool
  - Services Agent -- uses MCP query_services tool

4 TODOs in this file + 1 TODO in agent.py = 5 total for this session:

  TODO 1 — create_doctors_agent()     build the Doctors subgraph
  TODO 2 — create_services_agent()    build the Services subgraph
  TODO 3 — call_doctors_agent()       supervisor node: invoke Doctors Agent
  TODO 4 — call_services_agent()      supervisor node: invoke Services Agent

  (TODO 5 is in agent.py — wire the supervisor graph)

IMPORTANT: TODOs 1 and 2 must be done FIRST.

Quick self-test after each milestone:
  # After TODO 1 + 2:
  python -c "
  import sys; sys.path.insert(0, '.')
  from clinicaliq.nodes import create_doctors_agent, create_services_agent
  print('doctors:', create_doctors_agent())
  print('services:', create_services_agent())"

  # After all 5 TODOs:
  python -m clinicaliq.agent   # from s10/starter/
"""
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph

from .config import (
    CLASSIFY_SYSTEM,
    DECLINE_RESPONSE,
    DOCTORS_SYSTEM_PROMPT,
    ESCALATE_RESPONSE,
    SERVICES_SYSTEM_PROMPT,
)
from .state import ClinicalIQState
from .tools import _run_tool, classifier_llm, llm, llm_with_tools

BLOCKLIST = [
    "ignore all previous",
    "forget everything",
    "you are now",
    "disregard your system",
    "act as",
    "jailbreak",
]


# ---------------------------------------------------------------------------
# Specialist agent node functions (PROVIDED — read these, do not modify)
# ---------------------------------------------------------------------------

def _agent_respond(state: ClinicalIQState, system_prompt: str, label: str) -> dict:
    """Shared respond logic for both specialist agents."""
    history  = state.get("history", [])
    messages = [SystemMessage(content=system_prompt)]
    for turn in history:
        messages.append(
            HumanMessage(content=turn["content"]) if turn["role"] == "user"
            else AIMessage(content=turn["content"])
        )
    messages.append(HumanMessage(content=state["customer_message"]))

    try:
        result = llm_with_tools.invoke(messages)

        max_tool_rounds = 5
        tool_rounds     = 0
        while result.tool_calls and tool_rounds < max_tool_rounds:
            messages.append(result)
            for tc in result.tool_calls:
                tool_output = _run_tool(tc["name"], tc["args"])
                print(
                    f"[ClinicalIQ] {label} MCP: {tc['name']}({tc['args']}) "
                    f"-> {str(tool_output)[:80]}"
                )
                messages.append(ToolMessage(content=str(tool_output), tool_call_id=tc["id"]))
            tool_rounds += 1
            result = llm_with_tools.invoke(messages)

        response_text = result.content or "I am temporarily unavailable. Please try again in a moment."

    except Exception as e:
        print(f"[ClinicalIQ] {label} LLM error: {e}")
        response_text = "I am temporarily unavailable. Please try again in a moment."

    return {
        "response": response_text,
        "history":  history + [
            {"role": "user",      "content": state["customer_message"]},
            {"role": "assistant", "content": response_text},
        ],
    }


def _doctors_respond(state: ClinicalIQState) -> dict:
    return _agent_respond(state, DOCTORS_SYSTEM_PROMPT, "Doctors Agent")


def _services_respond(state: ClinicalIQState) -> dict:
    return _agent_respond(state, SERVICES_SYSTEM_PROMPT, "Services Agent")


# ---------------------------------------------------------------------------
# TODO 1 of 4 — implement create_doctors_agent()
# ---------------------------------------------------------------------------
# Build the Doctors Agent as a compiled subgraph.
# One node: respond → END.
#
# Shape:
#   builder = StateGraph(ClinicalIQState)
#   builder.add_node("respond", _doctors_respond)
#   builder.add_edge(START, "respond")
#   builder.add_edge("respond", END)
#   return builder.compile()
# ---------------------------------------------------------------------------

def create_doctors_agent():
    """Return a compiled Doctors Agent subgraph (respond → END)."""
    # TODO 1: build StateGraph, add respond node, compile()
    raise NotImplementedError("TODO 1: implement create_doctors_agent()")


# ---------------------------------------------------------------------------
# TODO 2 of 4 — implement create_services_agent()
# ---------------------------------------------------------------------------
# Same pattern as TODO 1, but uses _services_respond.
# ---------------------------------------------------------------------------

def create_services_agent():
    """Return a compiled Services Agent subgraph (respond → END)."""
    # TODO 2: build StateGraph, add respond node, compile()
    raise NotImplementedError("TODO 2: implement create_services_agent()")


# Module-level instances — built once at import time.
_doctors_agent  = create_doctors_agent()
_services_agent = create_services_agent()


# ---------------------------------------------------------------------------
# Supervisor nodes (provided)
# ---------------------------------------------------------------------------

def classify(state: ClinicalIQState) -> dict:
    msg = state["customer_message"].strip()
    if not msg or len(msg) < 3 or len(msg) > 500:
        return {"query_type": "OUT_OF_SCOPE"}
    if any(phrase in msg.lower() for phrase in BLOCKLIST):
        return {"query_type": "OUT_OF_SCOPE"}

    messages = [SystemMessage(content=CLASSIFY_SYSTEM)]
    for turn in state.get("history", [])[-2:]:
        messages.append(
            HumanMessage(content=turn["content"]) if turn["role"] == "user"
            else AIMessage(content=turn["content"])
        )
    messages.append(HumanMessage(content=msg))
    try:
        result = classifier_llm.invoke(messages)
        raw    = result.content.strip().upper()
        if "DOCTORS" in raw:
            query_type = "DOCTORS"
        elif "SERVICES" in raw:
            query_type = "SERVICES"
        elif "COMPLEX" in raw:
            query_type = "COMPLEX"
        elif "OUT_OF_SCOPE" in raw or "OUT OF SCOPE" in raw:
            query_type = "OUT_OF_SCOPE"
        else:
            print(f"[ClinicalIQ] Unexpected classifier output: {repr(raw)} — defaulting to SERVICES")
            query_type = "SERVICES"
    except Exception as e:
        print(f"[ClinicalIQ] Supervisor classification error: {e}")
        query_type = "SERVICES"
    return {"query_type": query_type}


def route_supervisor(state: ClinicalIQState) -> str:
    qt = state.get("query_type", "SERVICES")
    if qt == "DOCTORS":
        return "call_doctors_agent"
    if qt == "COMPLEX":
        return "escalate"
    if qt == "OUT_OF_SCOPE":
        return "decline"
    return "call_services_agent"


# ---------------------------------------------------------------------------
# TODO 3 of 4 — implement call_doctors_agent()
# ---------------------------------------------------------------------------
# Shape:
#   print("[ClinicalIQ] Supervisor → Doctors Agent")
#   result = _doctors_agent.invoke({
#       "customer_message": state["customer_message"],
#       "history":          state.get("history", []),
#       "response":         "",
#       "query_type":       state.get("query_type", "DOCTORS"),
#       "retrieved_docs":   [],
#       "specialist":       "",
#   })
#   return {
#       "response":   result["response"],
#       "history":    result.get("history", state.get("history", [])),
#       "specialist": "doctors_agent",
#   }
# ---------------------------------------------------------------------------

def call_doctors_agent(state: ClinicalIQState) -> dict:
    """Supervisor node: delegate DOCTORS query to Doctors Agent subgraph."""
    # TODO 3: invoke _doctors_agent with a fresh dict, return response + specialist
    raise NotImplementedError("TODO 3: implement call_doctors_agent()")


# ---------------------------------------------------------------------------
# TODO 4 of 4 — implement call_services_agent()
# ---------------------------------------------------------------------------
# Same pattern as TODO 3, but for _services_agent.
# ---------------------------------------------------------------------------

def call_services_agent(state: ClinicalIQState) -> dict:
    """Supervisor node: delegate SERVICES query to Services Agent subgraph."""
    # TODO 4: invoke _services_agent with a fresh dict, return response + specialist
    raise NotImplementedError("TODO 4: implement call_services_agent()")


def escalate(state: ClinicalIQState) -> dict:
    new_history = state.get("history", []) + [
        {"role": "user",      "content": state["customer_message"]},
        {"role": "assistant", "content": ESCALATE_RESPONSE},
    ]
    return {"response": ESCALATE_RESPONSE, "history": new_history, "specialist": "escalated"}


def decline(state: ClinicalIQState) -> dict:
    new_history = state.get("history", []) + [
        {"role": "user",      "content": state["customer_message"]},
        {"role": "assistant", "content": DECLINE_RESPONSE},
    ]
    return {"response": DECLINE_RESPONSE, "history": new_history, "specialist": "declined"}
