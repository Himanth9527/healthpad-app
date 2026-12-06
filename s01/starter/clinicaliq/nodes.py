"""
clinicaliq/nodes.py
--------------------
Node functions for the HealthPad graph.

Each node is a plain Python function:
  - Input : the full HealthPadState (read-only)
  - Output: a dict containing ONLY the keys this node changed
             (LangGraph merges it into the state automatically)
"""
from langchain_core.messages import HumanMessage, SystemMessage

from .config import SYSTEM_PROMPT
from .state import HealthPadState
from .tools import llm


# ---------------------------------------------------------------------------
# TODO 4 of 5 -- HealthPad response node
# ---------------------------------------------------------------------------
# Implement the healthpad_response() function so it:
#
#   1. Builds a messages list:
#        messages = [
#            SystemMessage(content=SYSTEM_PROMPT),
#            HumanMessage(content=state["customer_message"]),
#        ]
#
#   2. Calls the LLM inside a try / except block:
#        result = llm.invoke(messages)
#
#   3. On success  → return {"response": result.content}
#      On exception → print the error with a [HealthPad] prefix
#                      and return a safe fallback string so the
#                      agent never crashes mid-conversation.
#
# ---------------------------------------------------------------------------

def healthpad_response(state: HealthPadState) -> dict:
    """Call the LLM and return the HealthPad response."""
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=state["customer_message"]),
    ]
    try:
        result = llm.invoke(messages)
        return {"response": result.content}
    except Exception as exc:
        print(f"[HealthPad] LLM error: {exc}")
        return {
            "response": (
                "I'm sorry, I'm unable to respond right now. "
                "Please try again shortly."
            )
        }


# Backward-compatible alias.
respond = healthpad_response
