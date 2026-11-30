"""llm_client.chat_step: message conversion, streaming parsers and tier rules, against fake provider payloads."""
import json
import types as _t

import pytest
from google.genai import types

import llm_client as L


def ns(**kw):
    return _t.SimpleNamespace(**kw)


TOOLS = [{"name": "create_reminder", "description": "d",
          "parameters": {"type": "object", "properties": {"message": {"type": "string"}}, "required": ["message"]}},
         {"name": "list_reminders", "description": "d", "parameters": {"type": "object", "properties": {}}}]


# ---- Gemini ------------------------------------------------------------------------------------------------------------
def test_gemini_declarations_skip_empty_parameter_schemas():
    decls = L._gemini_tools(TOOLS)[0].function_declarations
    assert decls[0].name == "create_reminder" and decls[0].parameters_json_schema["required"] == ["message"]
    assert decls[1].parameters_json_schema is None and decls[1].parameters is None


def test_gemini_contents_replay_its_own_turn_verbatim_with_signatures():
    model_content = types.Content(role="model", parts=[types.Part(function_call=types.FunctionCall(name="create_reminder", args={"message": "x"}, id="g1"),
                                                                  thought_signature=b"sig")])
    msgs = [{"role": "user", "content": "remind me"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "g1", "name": "create_reminder", "args": {"message": "x"}}],
             "raw": {"provider": "gemini", "data": model_content}},
            {"role": "tool", "id": "g1", "name": "create_reminder", "content": "Reminder set.", "native_id": "g1"}]
    contents = L._gemini_contents(msgs)
    assert [c.role for c in contents] == ["user", "model", "user"]
    assert contents[1] is model_content and contents[1].parts[0].thought_signature == b"sig"
    fr = contents[2].parts[0].function_response
    assert fr.name == "create_reminder" and fr.response == {"result": "Reminder set."} and fr.id == "g1"


def test_two_tool_results_share_one_user_content():
    model_content = types.Content(role="model", parts=[types.Part(function_call=types.FunctionCall(name="a", args={})),
                                                       types.Part(function_call=types.FunctionCall(name="b", args={}))])
    msgs = [{"role": "user", "content": "x"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "name": "a", "args": {}}, {"id": "2", "name": "b", "args": {}}],
             "raw": {"provider": "gemini", "data": model_content}},
            {"role": "tool", "id": "1", "name": "a", "content": "A"}, {"role": "tool", "id": "2", "name": "b", "content": "B"}]
    contents = L._gemini_contents(msgs)
    assert len(contents) == 3 and len(contents[2].parts) == 2


def test_tool_activity_from_another_provider_is_flattened_to_text():
    msgs = [{"role": "user", "content": "x"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c9", "name": "list_reminders", "args": {}}], "raw": None},
            {"role": "tool", "id": "c9", "name": "list_reminders", "content": "1. call home"}]
    contents = L._gemini_contents(msgs)
    text = " ".join(p.text for c in contents for p in c.parts if p.text)
    assert "list_reminders" in text and "call home" in text
    assert not any(p.function_call or p.function_response for c in contents for p in c.parts)


def test_gemini_step_streams_text_and_collects_calls_in_order(monkeypatch):
    fc = types.FunctionCall(name="create_reminder", args={"message": "call home"}, id="g7")
    events = [
        ns(candidates=[ns(content=ns(parts=[ns(text="One sec. ", thought=False, function_call=None)]))]),
        ns(candidates=[ns(content=ns(parts=[ns(text=None, thought=False, function_call=fc)]))]),
    ]
    client = ns(models=ns(generate_content_stream=lambda **kw: iter(events)))
    monkeypatch.setattr(L, "_gemini_client", client)
    monkeypatch.setattr(L, "_thinking_choice", {"m": None})
    got = []
    acc = L._StepAcc(got.append)
    res = L._chat_step_gemini("m", [{"role": "user", "content": "hi"}], TOOLS, "sys", acc, None)
    assert got == ["One sec. "] and res.text == "One sec. "
    assert [(c.name, c.args, c.native_id) for c in res.tool_calls] == [("create_reminder", {"message": "call home"}, "g7")]
    assert res.raw["provider"] == "gemini" and len(res.raw["data"].parts) == 2


def test_gemini_thought_parts_are_not_shown(monkeypatch):
    events = [ns(candidates=[ns(content=ns(parts=[ns(text="thinking...", thought=True, function_call=None),
                                                  ns(text="Answer.", thought=False, function_call=None)]))])]
    monkeypatch.setattr(L, "_gemini_client", ns(models=ns(generate_content_stream=lambda **kw: iter(events))))
    monkeypatch.setattr(L, "_thinking_choice", {"m": None})
    res = L._chat_step_gemini("m", [{"role": "user", "content": "hi"}], [], "", L._StepAcc(None), None)
    assert res.text == "Answer."


def test_empty_gemini_reply_is_an_error_so_the_next_tier_runs(monkeypatch):
    events = [ns(candidates=[ns(content=ns(parts=[]))])]
    monkeypatch.setattr(L, "_gemini_client", ns(models=ns(generate_content_stream=lambda **kw: iter(events))))
    monkeypatch.setattr(L, "_thinking_choice", {"m": None})
    with pytest.raises(ValueError):
        L._chat_step_gemini("m", [{"role": "user", "content": "hi"}], [], "", L._StepAcc(None), None)


# ---- OpenAI-compatible --------------------------------------------------------------------------------------------------
def test_openai_messages_carry_tool_calls_and_results():
    out = L._openai_messages([
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "name": "create_reminder", "args": {"message": "x"}}]},
        {"role": "tool", "id": "c1", "name": "create_reminder", "content": "ok"}], "sys")
    assert out[0] == {"role": "system", "content": "sys"}
    assert out[2]["tool_calls"][0]["function"] == {"name": "create_reminder", "arguments": '{"message": "x"}'}
    assert out[3] == {"role": "tool", "tool_call_id": "c1", "content": "ok"}


class FakeResp:
    def __init__(self, lines, ok=True, status=200, text=""):
        self.lines, self.ok, self.status_code, self.text, self.encoding = lines, ok, status, text, None

    def iter_lines(self, decode_unicode=True):
        return iter(self.lines)

    def close(self):
        pass


def sse(*chunks):
    return [f"data: {json.dumps(c)}" for c in chunks] + ["", "data: [DONE]"]


TIER = {"name": "t", "base_url": "http://x", "model": "m", "api_key_env": "T_KEY", "rpd": None}


def test_sse_parses_text_and_fragmented_tool_calls(monkeypatch):
    monkeypatch.setenv("T_KEY", "k")
    lines = sse({"choices": [{"delta": {"content": "Okay. "}}]},
                {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_a", "function": {"name": "create_reminder", "arguments": '{"mess'}}]}}]},
                {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"name": "create_reminder", "arguments": 'age": "call home"}'}}]}}]},
                {"choices": [{"delta": {"tool_calls": [{"index": 1, "id": "call_b", "function": {"name": "list_reminders", "arguments": ""}}]}}]})
    monkeypatch.setattr(L.requests, "post", lambda *a, **k: FakeResp(lines))
    got = []
    res = L._chat_step_openai(TIER, [{"role": "user", "content": "x"}], TOOLS, "sys", L._StepAcc(got.append), None)
    assert got == ["Okay. "]
    assert [(c.id, c.name, c.args) for c in res.tool_calls] == [("call_a", "create_reminder", {"message": "call home"}), ("call_b", "list_reminders", {})]


def test_malformed_tool_arguments_become_an_error_marker_not_a_crash(monkeypatch):
    monkeypatch.setenv("T_KEY", "k")
    lines = sse({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "a", "function": {"name": "create_reminder", "arguments": "{oops"}}]}}]})
    monkeypatch.setattr(L.requests, "post", lambda *a, **k: FakeResp(lines))
    res = L._chat_step_openai(TIER, [{"role": "user", "content": "x"}], TOOLS, "", L._StepAcc(None), None)
    assert "_error" in res.tool_calls[0].args


def test_stream_rejected_with_tools_retries_blocking_once(monkeypatch):
    monkeypatch.setenv("T_KEY", "k")
    monkeypatch.setattr(L.requests, "post", lambda *a, **k: FakeResp([], ok=False, status=400, text="stream+tools unsupported"))
    monkeypatch.setattr(L, "_post_chat_completion_payload", lambda tier, key, payload: {"choices": [{"message": {"content": "Hello.", "tool_calls": None}}]})
    res = L._chat_step_openai(TIER, [{"role": "user", "content": "x"}], TOOLS, "", L._StepAcc(None), None)
    assert res.text == "Hello."


def test_outage_is_not_retried_as_blocking(monkeypatch):
    monkeypatch.setenv("T_KEY", "k")
    monkeypatch.setattr(L.requests, "post", lambda *a, **k: FakeResp([], ok=False, status=429, text="slow down"))
    with pytest.raises(ValueError):
        L._chat_step_openai(TIER, [{"role": "user", "content": "x"}], TOOLS, "", L._StepAcc(None), None)


# ---- tier rules ---------------------------------------------------------------------------------------------------------------
@pytest.fixture()
def tiers(monkeypatch):
    monkeypatch.setattr(L, "cloud_available", lambda: True)
    monkeypatch.setattr(L, "CLOUD_TIERS", [{"model": "g1", "rpd": 5}])
    monkeypatch.setattr(L, "FALLBACK_TIERS", [dict(TIER)])
    monkeypatch.setenv("T_KEY", "k")
    monkeypatch.setattr(L._quota, "can_use", lambda m: True)
    monkeypatch.setattr(L._quota, "record", lambda m: None)


def ok_result(model, text="hi", source="cloud"):
    return L.StepResult(text=text, tool_calls=[], source=source, model=model)


def test_falls_to_next_tier_when_nothing_was_delivered(tiers, monkeypatch):
    monkeypatch.setattr(L, "_chat_step_gemini", lambda *a, **k: (_ for _ in ()).throw(ValueError("[rate_limited] boom")))
    monkeypatch.setattr(L, "_chat_step_openai", lambda *a, **k: ok_result("t:m", source="fallback"))
    assert L.chat_step([{"role": "user", "content": "x"}], TOOLS).model == "t:m"


def test_never_switches_tier_after_text_was_delivered(tiers, monkeypatch):
    def gemini(model, messages, tools, sp, acc, cc):
        acc.add_text("Partial ")
        raise ValueError("stream died")
    monkeypatch.setattr(L, "_chat_step_gemini", gemini)
    monkeypatch.setattr(L, "_chat_step_openai", lambda *a, **k: pytest.fail("must not switch after partial output"))
    got = []
    res = L.chat_step([{"role": "user", "content": "x"}], TOOLS, stream_callback=got.append)
    assert res.text == "Partial " and res.error and got == ["Partial "]


def test_no_tier_means_runtime_error_for_the_caller_to_handle(tiers, monkeypatch):
    monkeypatch.setattr(L, "_chat_step_gemini", lambda *a, **k: (_ for _ in ()).throw(ValueError("a")))
    monkeypatch.setattr(L, "_chat_step_openai", lambda *a, **k: (_ for _ in ()).throw(ValueError("b")))
    with pytest.raises(RuntimeError):
        L.chat_step([{"role": "user", "content": "x"}], TOOLS)


def test_tool_calling_available_needs_a_key_or_cloud(monkeypatch):
    monkeypatch.setattr(L, "cloud_available", lambda: False)
    monkeypatch.setattr(L, "FALLBACK_TIERS", [dict(TIER)])
    monkeypatch.delenv("T_KEY", raising=False)
    assert not L.tool_calling_available()
    monkeypatch.setenv("T_KEY", "k")
    assert L.tool_calling_available()
