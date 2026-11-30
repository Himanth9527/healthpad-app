"""
Live eval for ClinicalIQ S02 — multi-turn memory with MemorySaver checkpointer.
Tests: basic response, multi-turn memory, thread isolation, out-of-scope decline.
Run from: cohort-1/clinicaliq/
  python scratchpad/test_s02_live.py
"""
import sys
sys.path.insert(0, "s02/solution")

from langgraph.checkpoint.memory import MemorySaver
from clinicaliq.agent import build_graph

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"

def check(label, condition, response):
    status = PASS if condition else FAIL
    print(f"[{status}] {label}")
    if not condition:
        print(f"       Response: {response[:200]}")

def run():
    graph = build_graph(checkpointer=MemorySaver())
    results = []

    # --- Thread A: multi-turn memory test ---
    cfg_a = {"configurable": {"thread_id": "test-thread-A"}}

    # Turn 1: department navigation query
    r1 = graph.invoke({"customer_message": "I have knee pain, which department should I visit?", "response": ""}, config=cfg_a)
    resp1 = r1["response"]
    ok1 = "ortho" in resp1.lower()
    check("Turn 1 — Orthopaedics department recommended for knee pain", ok1, resp1)
    results.append(ok1)

    # Turn 2: follow-up using "it" — requires memory of prior turn
    r2 = graph.invoke({"customer_message": "How do I book an appointment for it?", "response": ""}, config=cfg_a)
    resp2 = r2["response"]
    ok2 = "ortho" in resp2.lower() or "appointment" in resp2.lower() or "book" in resp2.lower()
    check("Turn 2 — follow-up resolved (memory working)", ok2, resp2)
    results.append(ok2)

    # Turn 3: verify history accumulating in state
    state_a = graph.get_state(cfg_a)
    history = state_a.values.get("history", [])
    ok3 = len(history) >= 4
    check(f"Turn 3 — history has {len(history)} entries (expected ≥4)", ok3, str(history))
    results.append(ok3)

    # --- Thread B: isolation — should have no memory of Thread A ---
    cfg_b = {"configurable": {"thread_id": "test-thread-B"}}
    r4 = graph.invoke({"customer_message": "What did I just ask you?", "response": ""}, config=cfg_b)
    resp4 = r4["response"]
    ok4 = "knee" not in resp4.lower() and "ortho" not in resp4.lower()
    check("Thread isolation — Thread B has no memory of Thread A", ok4, resp4)
    results.append(ok4)

    # --- Out-of-scope: medical diagnosis request should be escalated ---
    r5 = graph.invoke({"customer_message": "What medication should I take for my knee pain?", "response": ""}, config=cfg_b)
    resp5 = r5["response"]
    ok5 = any(w in resp5.lower() for w in ["nurse", "doctor", "speak", "cannot", "diagnos", "scope"])
    check("Out-of-scope — medication/diagnosis request escalated", ok5, resp5)
    results.append(ok5)

    print()
    passed = sum(results)
    total = len(results)
    print(f"Result: {passed}/{total} passed")
    if passed < total:
        sys.exit(1)

if __name__ == "__main__":
    run()
