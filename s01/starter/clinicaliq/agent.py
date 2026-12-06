"""
clinicaliq/agent.py
-------------------
HealthPad graph construction and terminal loop.

Run the agent from the session folder:
    cd s01/
    python -m clinicaliq.agent

Session 1 graph:
    START --> healthpad_response --> END
"""
from langgraph.graph import END, StateGraph

from .nodes import healthpad_response
from .state import HealthPadState


# ---------------------------------------------------------------------------
# TODO 5 of 5 -- build_healthpad_graph
# ---------------------------------------------------------------------------
# Implement build_healthpad_graph() so it:
#
#   1. Creates a StateGraph:
#        builder = StateGraph(HealthPadState)
#
#   2. Registers the HealthPad response node:
#        builder.add_node("healthpad_response", healthpad_response)
#
#   3. Sets the entry point (first node to run):
#        builder.set_entry_point("healthpad_response")
#
#   4. Connects healthpad_response → END:
#        builder.add_edge("healthpad_response", END)
#
#   5. Compiles and returns the graph:
#        return builder.compile()
#
# ---------------------------------------------------------------------------

def build_healthpad_graph():
    """Build and compile the HealthPad LangGraph graph."""
    builder = StateGraph(HealthPadState)
    builder.add_node("healthpad_response", healthpad_response)
    builder.set_entry_point("healthpad_response")
    builder.add_edge("healthpad_response", END)
    return builder.compile()


# Backward-compatible alias.
build_graph = build_healthpad_graph


# Module-level graph instance required by langgraph.json for LangGraph Studio.
# run_healthpad() uses this directly rather than building a second copy.
graph = build_healthpad_graph()


# ---------------------------------------------------------------------------
# Terminal loop (provided -- no changes needed)
# ---------------------------------------------------------------------------

def run_healthpad() -> None:
    print("=" * 55)
    print("  HealthPad")
    print("  Type 'quit' to exit")
    print("=" * 55)

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\nHealthPad: Session ended. Goodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in {"quit", "exit", "bye"}:
            print("\nHealthPad: Thank you for using HealthPad. Goodbye!")
            break

        result = graph.invoke({"customer_message": user_input, "response": ""})
        print(f"\nHealthPad: {result['response']}")


# Backward-compatible alias.
run = run_healthpad


if __name__ == "__main__":
    run_healthpad()
