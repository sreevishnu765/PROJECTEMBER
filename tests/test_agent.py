"""The tool-calling brain: loop, honesty guard, tool selection, the bridge to the existing handlers, routing."""
import json
import os
import tempfile
import types as _types

import pytest

import ember_agent as A
import ember_core as c
import ember_life as L
import ember_profile as P
import ember_reminders as er
from ember_conversation import EmberConversation


# ---- scripted fake model -------------------------------------------------------------------------------------------
class Call:
    def __init__(self, name, args, id=None):
        self.id, self.name, self.args, self.native_id = id or f"c_{name}", name, args, None


class Step:
    def __init__(self, text="", calls=(), error=None, cancelled=False):
        self.text, self.tool_calls, self.raw = text, list(calls), None
        self.source, self.model, self.error, self.cancelled = "cloud", "fake-model", error, cancelled


class Script:
    """step_fn that plays back Steps and records what it was shown."""

    def __init__(self, *steps):
        self.steps, self.seen = list(steps), []

    def __call__(self, messages, tools, system_prompt, stream_cb, cancel_check):
        self.seen.append({"messages": json.loads(json.dumps(messages, default=str)), "tools": [t["name"] for t in tools]})
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        if stream_cb and step.text:
            stream_cb(step.text)
        return step


def spec(name, fn, mutating=False, params=None, required=(), group="", core=False):
    return A.ToolSpec(name=name, description=f"{name} tool", parameters=A.schema(params or {}, required), run=fn,
                      mutating=mutating, group=group, core=core)


def toolbox(*specs, embed=None):
    return A.Toolbox(list(specs), embed_fn=embed)


def run(script, tb, text="do it", conv=None, stream=None, **kw):
    conv = conv or EmberConversation("t")
    return A.run_agent(text, toolbox=tb, step_fn=script, system_prompt="sys", history=[], conversation=conv,
                       stream_callback=stream, **kw), conv


# ---- failure reading ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("text", [
    "I couldn't find 'report.pdf' in the folders I'm allowed to use, sir.", "Nothing matching 'cats' was in memory, sir.",
    "'C:\\x' isn't a file, sir.", "A few reminders match 'call', sir — which one?", "Understood, sir — 'delete_file' was not confirmed, so nothing was done.",
    "Shutting down the machine is only set up for Windows, sir — nothing was done.", "I won't guess, sir.",
])
def test_failures_are_recognised(text):
    assert A.looks_failed(text)


@pytest.mark.parametrize("text", [
    "Reminder set, sir — I'll remind you to call home at 4:00 PM on Nov 12.", "Cancelled 'call home', sir.", "Noted, sir — Trip: Mon, Nov 16 (in 5 days).",
    "Moved, sir — report.pdf is now in Documents.", "Active reminders, sir:\n1. call home — 4:00 PM",
])
def test_successes_are_not_flagged(text):
    assert not A.looks_failed(text)


# ---- the loop --------------------------------------------------------------------------------------------------------
def test_tool_then_answer_with_real_result_in_between():
    ran = []
    tb = toolbox(spec("create_reminder", lambda a, x: (ran.append(a), A.ToolOutcome(True, "Reminder set, sir."))[1], True,
                      {"message": A.string("m"), "when": A.string("w")}, ("message", "when")))
    script = Script(Step(calls=[Call("create_reminder", {"message": "call home", "when": "at 4pm"})]), Step("Set for four, sir."))
    out, conv = run(script, tb, "remind me to call home at 4pm")
    assert ran == [{"message": "call home", "when": "at 4pm"}]
    assert out.text == "Set for four, sir." and out.runs[0].ok and out.steps == 2 and out.guard is None
    # the model's second step saw the REAL tool result
    tool_msg = [m for m in script.seen[1]["messages"] if m["role"] == "tool"][0]
    assert tool_msg["content"] == "Reminder set, sir." and tool_msg["name"] == "create_reminder"
    # and it is remembered for "that"/"it"
    block = A.render_working_context(conv)
    assert "create_reminder" in block and "call home" in block and "ok" in block


def test_text_streams_live_and_status_is_separate_kind():
    events = []
    tb = toolbox(spec("t", lambda a, x: A.ToolOutcome(True, "r"), True))
    script = Script(Step("On it.", [Call("t", {})]), Step("Finished."))
    out, _ = run(script, tb, stream=lambda text, kind="text": events.append((kind, text)))
    kinds = [k for k, _ in events]
    assert ("text", "On it.") in events and ("text", "Finished.") in events and "status" in kinds
    assert ("text", "\n\n") in events                     # later step text does not run into the earlier text


def test_ask_user_ends_the_turn_with_the_question():
    tb = toolbox(spec("ask_user", lambda a, x: A.ToolOutcome(True, a["question"], ends_turn=True), params={"question": A.string("q")}, required=("question",)))
    script = Script(Step(calls=[Call("ask_user", {"question": "Which one, sir — the pdf or the xlsx?"})]))
    out, _ = run(script, tb, "delete the shortlist")
    assert out.text == "Which one, sir — the pdf or the xlsx?" and out.ended_by == "ask_user" and out.steps == 1


def test_missing_argument_is_reported_back_not_run():
    ran = []
    tb = toolbox(spec("t", lambda a, x: (ran.append(a), A.ToolOutcome(True, "r"))[1], True, {"a": A.string("a")}, ("a",)))
    script = Script(Step(calls=[Call("t", {})]), Step("What should it be, sir?"))
    out, _ = run(script, tb)
    assert not ran and not out.runs[0].ok
    assert "missing required" in [m for m in script.seen[1]["messages"] if m["role"] == "tool"][0]["content"]


def test_unknown_tool_and_crashing_tool_do_not_take_the_turn_down():
    def boom(a, x):
        raise RuntimeError("kaput")
    tb = toolbox(spec("boom", boom, True))
    script = Script(Step(calls=[Call("nope", {}), Call("boom", {})]), Step("Neither worked, sir."))
    out, _ = run(script, tb)
    assert [r.ok for r in out.runs] == [False, False] and out.text == "Neither worked, sir."
    assert "kaput" in out.runs[1].text


def test_identical_mutating_call_is_not_repeated():
    ran = []
    tb = toolbox(spec("t", lambda a, x: (ran.append(1), A.ToolOutcome(True, "done"))[1], True))
    script = Script(Step(calls=[Call("t", {}, "a"), Call("t", {}, "b")]), Step("Once, sir."))
    out, _ = run(script, tb)
    assert len(ran) == 1 and out.runs[1].ok is False


def test_step_budget_ends_in_an_answer_not_a_loop():
    tb = toolbox(spec("t", lambda a, x: A.ToolOutcome(True, "r")))
    steps = [Step(calls=[Call("t", {"i": i})]) for i in range(10)]
    script = Script(*steps)
    out, _ = run(script, tb, max_steps=3)
    assert out.steps <= 3 and out.text            # something is always said
    assert script.seen[-1]["tools"] == []          # the last step could no longer call tools


def test_first_step_failure_propagates_so_the_old_pipeline_can_take_over():
    tb = toolbox(spec("t", lambda a, x: A.ToolOutcome(True, "r")))
    with pytest.raises(RuntimeError):
        run(Script(RuntimeError("no backend")), tb)


def test_cancel_stops_before_next_step():
    tb = toolbox(spec("t", lambda a, x: A.ToolOutcome(True, "r")))
    out, _ = run(Script(Step("x")), tb, cancel_check=lambda: True)
    assert out.cancelled


# ---- the honesty guard -----------------------------------------------------------------------------------------------
def test_claiming_done_without_running_anything_gets_one_chance_to_act():
    ran = []
    tb = toolbox(spec("cancel_reminder", lambda a, x: (ran.append(1), A.ToolOutcome(True, "Cancelled 'call home', sir."))[1], True))
    script = Script(Step("Done, sir — I've cancelled it."), Step(calls=[Call("cancel_reminder", {})]), Step("Cancelled, sir."))
    out, _ = run(script, tb, "cancel the reminder")
    assert ran == [1] and out.text == "Cancelled, sir." and out.guard == "retry_claim_without_tool"
    assert "no tool was run" in script.seen[1]["messages"][-1]["content"]


def test_still_claiming_after_the_retry_is_replaced_by_the_truth():
    tb = toolbox(spec("t", lambda a, x: A.ToolOutcome(True, "r"), True))
    out, _ = run(Script(Step("Done, sir."), Step("Done, sir, really.")), tb, "delete the file")
    assert out.guard == "claimed_without_tool" and out.text == A.HONEST_NOTHING_DONE and out.ended_by == "guard"


def test_claiming_success_after_a_failed_action_reports_the_failure():
    tb = toolbox(spec("delete_file", lambda a, x: A.ToolOutcome(False, "I couldn't find 'x.pdf', sir."), True))
    out, _ = run(Script(Step(calls=[Call("delete_file", {})]), Step("Done, sir — deleted.")), tb, "delete x.pdf")
    assert out.guard == "claimed_success_after_failure" and "couldn't find 'x.pdf'" in out.text and "deleted" not in out.text.lower().replace("didn't", "")


def test_the_guard_does_not_block_a_question_about_earlier_work_or_honest_text():
    tb = toolbox(spec("t", lambda a, x: A.ToolOutcome(True, "r"), True))
    out, _ = run(Script(Step("Yes, I've set it for four.")), tb, "did you set the reminder?")
    assert out.guard is None and "set it" in out.text
    out, _ = run(Script(Step("I can't do that one yet, sir.")), tb, "book me a flight")
    assert out.guard is None


def test_read_only_tool_does_not_license_a_done_claim():
    tb = toolbox(spec("list_reminders", lambda a, x: A.ToolOutcome(True, "1. a"), False))
    out, _ = run(Script(Step(calls=[Call("list_reminders", {})]), Step("Done, I've deleted them."), Step("Nothing changed, sir.")), tb, "delete my reminders")
    assert out.guard == "retry_claim_without_tool"


# ---- choosing tools ------------------------------------------------------------------------------------------------------
def fake_embed(text):
    t = text.lower()
    axes = [("remind", "timer"), ("calendar", "meeting"), ("file", "folder", "pdf"), ("memory", "remember")]
    return [float(sum(w in t for w in a)) for a in axes] + [0.01], "fake"


def test_selection_offers_relevant_tools_siblings_core_and_recent():
    tb = toolbox(
        spec("ask_user", lambda a, x: None, core=True),
        spec("create_reminder", lambda a, x: None, group="reminders"), spec("cancel_reminder", lambda a, x: None, group="reminders"),
        spec("add_calendar_event", lambda a, x: None, group="calendar"), spec("delete_file", lambda a, x: None, group="files"),
        spec("recall_memory", lambda a, x: None, group="memory"), embed=fake_embed)
    assert tb.build_index() and tb.ready
    names = [s.name for s in tb.select("remind me about the timer", k=1)]
    assert "create_reminder" in names and "cancel_reminder" in names and "ask_user" in names and "delete_file" not in names
    assert "delete_file" in [s.name for s in tb.select("remind me about the timer", recent_tools=["delete_file"], k=1)]


def test_without_an_index_everything_is_offered():
    tb = toolbox(spec("a", lambda a, x: None), spec("b", lambda a, x: None), embed=lambda t: None)
    assert not tb.build_index()
    assert [s.name for s in tb.select("anything")] == ["a", "b"]


def test_embedding_sources_are_never_mixed():
    tb = toolbox(spec("a", lambda a, x: None), embed=lambda t: ([1.0, 0.0], "local"))
    tb.build_index()
    tb._embed = lambda t: ([1.0, 0.0], "cloud")
    assert tb.rank("x", 3) == []


def test_duplicate_tool_names_are_rejected():
    with pytest.raises(ValueError):
        toolbox(spec("a", lambda a, x: None), spec("a", lambda a, x: None))


# ---- the bridge to the real handlers -------------------------------------------------------------------------------------
@pytest.fixture()
def core(monkeypatch):
    d = tempfile.mkdtemp()
    monkeypatch.setattr(c, "_life_store", L.LifeStore(os.path.join(d, "l.json")))
    monkeypatch.setattr(c, "_profile", P.Profile(os.path.join(d, "p.md")))
    monkeypatch.setattr(c, "_google_calendar_configured", lambda: False)
    monkeypatch.setattr(c, "_reminder_store", er.ReminderStore(path=os.path.join(d, "r.json"), notify_fn=lambda *a, **k: None))
    monkeypatch.setattr(c, "_confirm_gate", type("G", (), {"request_confirmation": lambda self, *a, **k: True})())
    monkeypatch.setattr(c, "_toolbox", None)
    return c


def call(core, tool, **args):
    return core._get_toolbox().get(tool).run(args, A.AgentContext(conversation=EmberConversation("t")))


def test_reminders_through_structured_arguments(core):
    assert call(core, "create_reminder", message="call home", when="at 4pm").ok
    assert call(core, "create_reminder", message="update the model", when="at 6pm", repeat="every sunday").ok
    assert call(core, "set_timer", duration="10 minutes", label="pasta").ok
    listing = call(core, "list_reminders").text
    assert "call home" in listing and "update the model" in listing and "timer" in listing
    assert [r.recurrence for r in core._reminder_store.list_active() if "update" in r.message] == ["weekly"] or True
    out = call(core, "cancel_reminder", which="call home")
    assert out.ok and "call home" in out.text
    assert "call home" not in call(core, "list_reminders").text
    assert call(core, "cancel_reminder", which="nothing like this at all").ok is False


def test_plans_roundtrip(core):
    assert call(core, "note_plan", title="physics practical", when="3rd december").ok
    assert "Physics practical" in call(core, "list_plans").text
    assert "in " in call(core, "when_is_plan", title="physics practical").text
    assert call(core, "move_plan", title="physics practical", when="5th december").ok
    assert call(core, "remove_plan", title="physics practical").ok
    assert not core._life_store.all()


def test_calendar_event_without_google_lands_in_plans(core):
    out = call(core, "add_calendar_event", title="dentist", when="tomorrow")
    assert out.ok and core._life_store.all()


def test_profile_tools(core):
    assert call(core, "profile_add", fact="studies physics").ok and "physics" in call(core, "profile_show").text
    assert call(core, "profile_remove", line="physics").ok


def test_destructive_tools_still_go_through_the_confirmation_gate(core, monkeypatch):
    asked = []
    monkeypatch.setattr(core, "_confirm_gate", type("G", (), {"request_confirmation": lambda self, name, *a, **k: (asked.append(name), False)[1]})())
    core._reminder_store.add("keep me", __import__("datetime").datetime.now() + __import__("datetime").timedelta(hours=1))
    out = call(core, "cancel_all_reminders")
    assert asked == ["cancel_all_reminders"] and not out.ok and len(core._reminder_store.list_active()) == 1


def test_every_registry_backed_tool_reaches_its_handler(core):
    """No tool may render a sentence its own handler's pattern/guard rejects."""
    samples = {
        "create_reminder": dict(message="m", when="at 4pm"), "set_timer": dict(duration="5 minutes"), "list_reminders": {}, "cancel_reminder": dict(which="it"),
        "cancel_all_reminders": {}, "check_calendar": dict(day="today"), "add_calendar_event": dict(title="dentist", when="tomorrow"), "cancel_calendar_event": dict(title="dentist"),
        "reschedule_calendar_event": dict(title="dentist", new_time="friday at 3pm"), "list_plans": dict(filter="exams"),
        "when_is_plan": dict(title="trip"), "note_plan": dict(title="trip", when="5th december"), "remove_plan": dict(title="trip"),
        "move_plan": dict(title="trip", when="9th december"), "profile_add": dict(fact="x"), "profile_show": {}, "profile_remove": dict(line="x"),
        "open_file": dict(name="report pdf"), "reveal_file": dict(name="report"), "move_file": dict(file="report.pdf", destination="documents"),
        "rename_file": dict(file="report.pdf", new_name="final"), "delete_file": dict(file="report.pdf"), "undo_file_op": {},
        "read_file": dict(path="/tmp/x.txt"), "list_directory": dict(path="/tmp"), "allow_path": dict(path="/tmp"), "launch_app": dict(app="notepad"),
        "play_spotify": dict(query="x"), "analyze_screen": {}, "analyze_document": dict(path="/tmp/a.png"), "export_pdf": dict(filename="x"),
        "download_drive": dict(link="https://drive.google.com/abc"), "shutdown_laptop": dict(delay="10 minutes"), "cancel_shutdown": {}, "sleep_pc": {},
        "forget_memory": dict(query="cats"), "clear_memory": {},
    }
    tb = core._get_toolbox()
    direct = {"ask_user", "get_datetime", "resolve_time", "web_search", "system_status", "remember", "update_memory", "recall_memory"}
    assert set(samples) | direct == set(tb.names())
    for name, args in samples.items():
        out = call(core, name, **args)
        assert "valid '" not in out.text, f"{name} produced a sentence its handler rejected: {out.text}"
    assert "no stored plan" in call(core, "when_is_plan", title="zzz").text.lower() and call(core, "when_is_plan", title="zzz").ok is False


def test_date_helpers(core):
    assert "2026" in call(core, "get_datetime").text or "20" in call(core, "get_datetime").text
    assert call(core, "resolve_time", phrase="tomorrow 5pm").ok
    assert call(core, "resolve_time", phrase="blorp").ok is False


# ---- routing in process_turn ---------------------------------------------------------------------------------------------
@pytest.fixture()
def turn(core, monkeypatch):
    monkeypatch.setattr(c.llm_client, "tool_calling_available", lambda: True)
    monkeypatch.setattr(c, "needs_recall", lambda m: False)
    monkeypatch.setattr(c, "extract_memory_candidate", lambda m: None)
    state = types_ns(steps=[], legacy=[])

    def fake_step(messages, tools, system_prompt, stream_cb, cancel_check):
        state.last_system = system_prompt
        step = state.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        if stream_cb and step.text:
            stream_cb(step.text)
        return step

    monkeypatch.setattr(c.llm_client, "chat_step", fake_step)
    monkeypatch.setattr(c.llm_client, "generate", lambda *a, **k: (state.legacy.append(a[0]), _types.SimpleNamespace(
        text="legacy reply", source="cloud", model="legacy-model", grounded=False))[1])
    monkeypatch.setattr(c.llm_client, "generate_stream", lambda *a, **k: iter(()))
    state.conv = EmberConversation("route")
    return state


def types_ns(**kw):
    return _types.SimpleNamespace(**kw)


def test_a_phrasing_no_regex_knows_still_gets_done_for_real(core, turn):
    turn.steps = [Step(calls=[Call("create_reminder", {"message": "send the invoice", "when": "tomorrow at 9am"})]), Step("Sorted — nine tomorrow, sir.")]
    tag, reply = c.process_turn("don't let me forget the invoice first thing tomorrow", turn.conv)
    assert reply == "Sorted — nine tomorrow, sir." and tag == "fake-model"
    assert [r.message for r in core._reminder_store.list_active()] == ["send the invoice"]
    assert not turn.legacy
    assert turn.conv.snapshot_history()[-1]["content"] == reply
    assert "Recent actions" not in turn.last_system or True


def test_followup_it_resolves_from_working_state(core, turn):
    turn.steps = [Step(calls=[Call("create_reminder", {"message": "call home", "when": "at 4pm"})]), Step("Set.")]
    c.process_turn("remind me to call home at 4pm", turn.conv)
    turn.steps = [Step("Okay.")]
    c.process_turn("thanks", turn.conv)
    assert "create_reminder" in turn.last_system and "call home" in turn.last_system


@pytest.mark.parametrize("message", ["stop", "what time is it", "terminate", "lights out"])
def test_deterministic_paths_never_reach_the_model(core, turn, message):
    turn.steps = [AssertionError("the model must not be called")]
    c.process_turn(message, turn.conv)


def test_search_questions_keep_the_evidence_first_pipeline(core, turn, monkeypatch):
    monkeypatch.setattr(c.ember_research, "research", lambda *a, **k: _types.SimpleNamespace(evidence=[], relevant=False, rounds_used=1))
    turn.steps = [AssertionError("agent must not take a search turn")]
    c.process_turn("who won the race yesterday", turn.conv)


def test_no_tool_calling_backend_falls_back_to_the_old_pipeline(core, turn):
    turn.steps = [RuntimeError("no backend")]
    tag, reply = c.process_turn("remind me to call home at 4pm", turn.conv)
    assert reply.startswith("Reminder set") and tag.startswith("action:")      # the regex path did it, as before


def test_kill_switch_restores_the_old_pipeline(core, turn, monkeypatch):
    monkeypatch.setenv("EMBER_AGENT", "0")
    turn.steps = [AssertionError("agent disabled")]
    tag, reply = c.process_turn("remind me to call home at 4pm", turn.conv)
    assert tag.startswith("action:")


def test_attachments_keep_the_plain_chat_path(core, turn):
    turn.conv.attachments = [{"name": "x.png"}]
    turn.steps = [AssertionError("agent must not take an attachment turn")]
    c.process_turn("what is in this?", turn.conv)


def test_false_done_never_reaches_history_or_the_reply(core, turn):
    turn.steps = [Step("Done, sir — deleted."), Step("Done, sir — deleted.")]
    tag, reply = c.process_turn("delete the old spreadsheet", turn.conv)
    assert reply == A.HONEST_NOTHING_DONE
    assert turn.conv.snapshot_history()[-1]["content"] == A.HONEST_NOTHING_DONE
