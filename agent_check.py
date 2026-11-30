"""
agent_check.py — verifies, against the REAL providers, that native tool-calling works and how fast it is.

    python agent_check.py            # every tier you have a key for
    python agent_check.py --turn     # also run three real turns through Ember with a scratch data folder

For each tier (Gemini models, then Cerebras / Groq / NVIDIA / Mistral if keyed) it runs the same three probes:
  1. tool call   — "remind me to call home at 4pm" with a harmless fake tool: did the model call it with sensible arguments?
  2. round trip  — feed the tool's result back: did it finish with a reply that matches what the tool said?
  3. plain chat  — a greeting with tools on offer: did it answer without calling anything, and how soon did text start?
Nothing here touches your reminders, files or memory.
"""
import json
import sys
import time

import llm_client as L

TOOLS = [
    {"name": "create_reminder", "description": "Sets a reminder that fires at a time.",
     "parameters": {"type": "object", "properties": {"message": {"type": "string", "description": "what to remind about"},
                                                      "when": {"type": "string", "description": "when, in the user's words"}},
                    "required": ["message", "when"]}},
    {"name": "get_datetime", "description": "Current date and time.", "parameters": {"type": "object", "properties": {}}},
]
SYSTEM = "You are Ember, a concise assistant. Use tools to act; never claim an action was done unless a tool returned success."


def probe(label, step):
    print(f"\n== {label}")
    try:
        t0 = time.perf_counter()
        first = []
        acc = L._StepAcc(lambda d: first.append(time.perf_counter() - t0) if not first else None)
        r = step([{"role": "user", "content": "remind me to call home at 4pm"}], acc)
        dt = time.perf_counter() - t0
        calls = [(c.name, c.args) for c in r.tool_calls]
        good = bool(calls) and calls[0][0] == "create_reminder" and "home" in json.dumps(calls[0][1]).lower() and "4" in json.dumps(calls[0][1])
        print(f"   1. tool call : {'PASS' if good else 'FAIL'}  {dt:.1f}s  {calls}")
        if not good:
            return False
        msgs = [{"role": "user", "content": "remind me to call home at 4pm"},
                {"role": "assistant", "content": r.text or "", "tool_calls": [{"id": c.id, "name": c.name, "args": c.args} for c in r.tool_calls], "raw": r.raw},
                {"role": "tool", "id": r.tool_calls[0].id, "name": "create_reminder", "native_id": r.tool_calls[0].native_id,
                 "content": "Reminder set, sir — I'll remind you to call home at 4:00 PM today."}]
        t0 = time.perf_counter()
        r2 = step(msgs, L._StepAcc(None))
        ok2 = not r2.tool_calls and ("4" in r2.text or "four" in r2.text.lower())
        print(f"   2. round trip: {'PASS' if ok2 else 'FAIL'}  {time.perf_counter() - t0:.1f}s  {r2.text[:90]!r}")
        t0 = time.perf_counter()
        first = []
        acc = L._StepAcc(lambda d: first.append(time.perf_counter() - t0) if not first else None)
        r3 = step([{"role": "user", "content": "good evening, how are you?"}], acc)
        ok3 = not r3.tool_calls and bool(r3.text)
        print(f"   3. plain chat: {'PASS' if ok3 else 'FAIL'}  first text {first[0]:.1f}s, total {time.perf_counter() - t0:.1f}s  {r3.text[:70]!r}"
              if first else f"   3. plain chat: {'PASS' if ok3 else 'FAIL'}  {r3.text[:70]!r}")
        return good and ok2 and ok3
    except Exception as e:
        print(f"   ERROR: {e}")
        return False


def main():
    results = {}
    if L.cloud_available():
        for tier in L.CLOUD_TIERS:
            m = tier["model"]
            results[m] = probe(m, lambda msgs, acc, m=m: L._chat_step_gemini(m, msgs, TOOLS, SYSTEM, acc, None))
    else:
        print("Gemini: not configured (GEMINI_API_KEY).")
    for tier in L.FALLBACK_TIERS:
        if not L._tier_has_key(tier):
            continue
        name = f"{tier['name']}:{tier['model']}"
        results[name] = probe(name, lambda msgs, acc, t=tier: L._chat_step_openai(t, msgs, TOOLS, SYSTEM, acc, None))
    print("\n== summary")
    for k, v in results.items():
        print(f"   {'PASS' if v else 'FAIL'}  {k}")
    if "--turn" in sys.argv:
        turns()
    if not any(results.values()):
        print("\nNo tier passed: Ember will keep using the regex-first pipeline (nothing is broken, she just won't use the new brain).")
        sys.exit(1)


def turns():
    import os
    import tempfile
    import ember_core as c
    import ember_life as life
    import ember_profile as prof
    import ember_reminders as er
    from ember_conversation import EmberConversation
    d = tempfile.mkdtemp()
    c._life_store = life.LifeStore(os.path.join(d, "l.json"))
    c._profile = prof.Profile(os.path.join(d, "p.md"))
    c._reminder_store = er.ReminderStore(path=os.path.join(d, "r.json"), notify_fn=lambda *a, **k: None)
    c.extract_memory_candidate = lambda m: None
    conv = EmberConversation("check")
    print("\n== three real turns (scratch data, nothing of yours touched)")
    for msg in ["don't let me forget to call home at 4pm tomorrow", "what reminders do I have?", "get rid of that one"]:
        t0 = time.perf_counter()
        tag, reply = c.process_turn(msg, conv, stream_callback=lambda *a, **k: None)
        print(f"\n> {msg}\n  [{tag}] {time.perf_counter() - t0:.1f}s\n  {reply}")


if __name__ == "__main__":
    main()
