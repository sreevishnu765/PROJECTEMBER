"""Re-applied 2026-11-12 (originals were not in the repo): xlsx reading, attachment reset, answer counts, voice learning."""
import json
import os
import tempfile
import types as _t

import numpy as np
import pytest

import ember_attachments as att
import ember_core as c
import ember_counts as C
import ember_voice_learn as V
from ember_conversation import EmberConversation


# ---- xlsx --------------------------------------------------------------------------------------------------------------
@pytest.fixture()
def workbook(tmp_path):
    from openpyxl import Workbook
    wb = Workbook()
    ws = wb.active
    ws.title = "Shortlist"
    ws.append(["Team", "Points", "Notes"])
    for i in range(1, 201):
        ws.append([f"Car {i}", i * 1.0, None if i % 2 else "pipe | and\nnewline"])
    ws["D2"] = "=1+1"          # written by openpyxl, so it has no cached value (Excel-saved files do)
    ws2 = wb.create_sheet("Empty")
    wb.create_sheet("Wide").append(list(range(45)))
    path = tmp_path / "N24Shortlist.xlsx"
    wb.save(path)
    return str(path)


def test_xlsx_is_kind_sheet_and_read_with_honest_caps(workbook):
    assert att._kind_for(".xlsx", b"PK\x03\x04") == "sheet" and att._kind_for(".xlsm", b"PK") == "sheet"
    text, err = att._read_workbook(workbook)
    assert err is None
    assert "[sheet: Shortlist] (showing the first 150 of 201 non-empty rows)" in text
    assert "Team | Points | Notes" in text and "Car 1 | 1" in text and "Car 149 |" in text and "Car 160" not in text
    assert "pipe / and newline" in text                      # cell separators can't be forged by cell content
    assert "[sheet: Empty]\n(empty)" in text
    assert "showing the first 30 of 45 columns" in text and " | 29" in text and " | 30" not in text.split("[sheet: Wide]")[1]


def test_formula_cells_show_saved_values_never_the_formula_text(workbook):
    text, _ = att._read_workbook(workbook)
    assert "=1+1" not in text            # a formula with no saved result reads as empty, never as raw formula text


def test_corrupt_workbook_and_legacy_xls_are_explained_not_guessed(tmp_path):
    bad = tmp_path / "bad.xlsx"
    bad.write_bytes(b"this is not a zip")
    text, err = att._read_workbook(str(bad))
    assert text == "" and "couldn't open the workbook" in err
    assert "old-format .xls" in att._describe_one({"path": str(bad), "kind": "xls"}, "", None)
    assert "no data could be read" in att._describe_one({"path": str(bad), "kind": "sheet"}, "", None)


def test_xlsx_flows_through_the_attachment_block(workbook):
    saved = [{"name": "N24Shortlist.xlsx", "path": workbook, "size": os.path.getsize(workbook), "kind": "sheet"}]
    block = att.build_block(saved, "summarise")
    assert "N24Shortlist.xlsx (sheet" in block and "Team | Points" in block and "can't be read" not in block


# ---- the new-conversation ghost ---------------------------------------------------------------------------------------
def test_new_conversation_forgets_attachments():
    conv = EmberConversation("x")
    conv.attachments = [{"name": "a"}]
    conv.attachment_context = ["old can't-read block", 5]
    conv.attachment_files = [{"name": "a", "kind": "image"}]
    conv.clear()
    assert conv.attachments is None and conv.attachment_context is None and conv.attachment_files is None
    assert att.augment_prompt("hello", conv) == "hello"


# ---- counts ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("message,want", [
    ("give me 10-15 research paper topics", 10), ("list 12 ideas for a project", 12), ("suggest five names for a dog", 5),
    ("top 5 movies of the year", 5), ("I need 3 reasons why", 3),
    ("set a timer for 10 minutes", None), ("give me up to 10 ideas", None), ("what is 2 plus 3", None), ("write 100 words on cats", None),
    ("remind me in 5 minutes", None), ("give me 50 topics", None), ("tell me about 4 wheel drive", None), ("hello there", None),
])
def test_requested_count(message, want):
    assert C.requested_count(message) == want


def test_shortfall_only_for_lists_that_stopped_short():
    seven = "\n".join(f"{i}. topic {i}" for i in range(1, 8))
    assert C.shortfall("give me 10-15 topics", seven) == (7, 10)
    assert C.shortfall("give me 10-15 topics", seven + "\n8. a\n9. b\n10. c") is None
    assert C.shortfall("give me 10 topics", "Prose only, no list.") is None
    assert C.shortfall("hello", seven) is None
    assert C.count_items("- a\n- b\n- c") == 3 and C.count_items("1. a\n   - sub\n2. b") == 2


def test_continuation_text_is_cleaned_of_chatter():
    assert C.clean_continuation("Sure, here are more:\n8. a\n9. b") == "8. a\n9. b"


@pytest.fixture()
def gen(monkeypatch):
    calls = []

    def fake_generate(prompt, **kw):
        calls.append((prompt, kw))
        return _t.SimpleNamespace(text="Here you go:\n8. eighth\n9. ninth\n10. tenth", source="cloud", model="m", grounded=False)

    monkeypatch.setattr(c.llm_client, "generate", fake_generate)
    return calls


def test_a_short_list_gets_exactly_one_continuation(gen):
    conv = EmberConversation("c")
    streamed = []
    seven = "\n".join(f"{i}. topic {i}" for i in range(1, 8))
    out = c._enforce_count("give me 10-15 topics", seven, "sys", [], conv, streamed.append)
    assert C.count_items(out) == 10 and out.startswith(seven) and "Here you go" not in out
    assert len(gen) == 1 and "numbered from 8" in gen[0][0] and "at least 10" in gen[0][0]
    assert streamed and "8. eighth" in streamed[0]
    assert gen[0][1]["history"][-1] == {"role": "assistant", "content": seven}


def test_no_continuation_when_satisfied_spoken_cancelled_or_unrelated(gen):
    conv = EmberConversation("c")
    ten = "\n".join(f"{i}. t" for i in range(1, 11))
    assert c._enforce_count("give me 10 topics", ten, "s", [], conv, None) == ten
    conv.spoken_reply = True
    seven = "\n".join(f"{i}. t" for i in range(1, 8))
    assert c._enforce_count("give me 10 topics", seven, "s", [], conv, None) == seven
    conv.spoken_reply = False
    conv.request_cancel()
    assert c._enforce_count("give me 10 topics", seven, "s", [], conv, None) == seven
    assert not gen


def test_continuation_failure_leaves_the_reply_alone(monkeypatch):
    monkeypatch.setattr(c.llm_client, "generate", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("down")))
    seven = "\n".join(f"{i}. t" for i in range(1, 8))
    assert c._enforce_count("give me 10 topics", seven, "s", [], EmberConversation("c"), None) == seven


def test_persona_states_the_rule():
    assert "states is a requirement" in open(os.path.join(os.path.dirname(c.__file__), "skills", "persona.md"), encoding="utf-8").read()


# ---- voice learning ---------------------------------------------------------------------------------------------------------
def tone(seconds=1.0):
    return (np.sin(np.linspace(0, 440 * seconds, int(16000 * seconds))) * 0.3).astype(np.float32)


@pytest.fixture()
def vlog(tmp_path):
    return V.VoiceLog(str(tmp_path / "log"), enabled=True, max_clips=5, max_age_days=60)


def test_record_keeps_wav_and_index_and_skips_bad_clips(vlog):
    assert vlog.record(tone(1.0), "what is the time")
    assert not vlog.record(tone(0.2), "too short") and not vlog.record(tone(25), "too long") and not vlog.record(None, "x") and not vlog.record(tone(), "  ")
    (e,) = vlog.entries()
    assert e["heard"] == "what is the time" and abs(vlog.load_audio(e).shape[0] - 16000) < 5


def test_disabled_log_records_nothing(tmp_path):
    log = V.VoiceLog(str(tmp_path / "off"), enabled=False)
    assert not log.record(tone(), "hello") and not os.path.exists(str(tmp_path / "off"))


def test_cap_and_age_remove_oldest_first(vlog):
    for i in range(8):
        vlog.record(tone(), f"utterance {i}")
    vlog.prune()
    assert [e["heard"] for e in vlog.entries()] == [f"utterance {i}" for i in range(3, 8)]
    assert len([f for f in os.listdir(vlog.dir) if f.endswith(".wav")]) == 5
    old = vlog.entries()
    lines = [json.dumps({**e, "ts": e["ts"] - 90 * 86400}) if e["heard"].endswith("3") else json.dumps(e) for e in old]
    open(vlog.index_path, "w").write("\n".join(lines) + "\n")
    vlog.prune()
    assert "utterance 3" not in [e["heard"] for e in vlog.entries()]


def test_purge_deletes_everything(vlog):
    vlog.record(tone(), "hello there")
    vlog.save_teacher({"x": "y"})
    assert vlog.purge() == 1 and vlog.entries() == [] and not os.path.exists(vlog.teacher_path)


def test_a_repeated_confirmed_mishearing_is_applied_with_the_teachers_capitalisation():
    live = "what did max will stop do"
    samples = [(live, "what did Max Verstappen do")] * 4 + [("so will you come", "so will you come")] * 6
    found = V.find_corrections(samples)
    assert [(h, m) for h, m, *_ in found["apply"]] == [("will stop", "Verstappen")] and not found["staged"]


def test_too_few_clips_or_weak_teacher_agreement_is_not_enough():
    two = V.find_corrections([("max will stop", "Max Verstappen")] * 2)
    assert not two["apply"] and "only 2" in two["rejected"][0][4]
    mixed = [("a will stop b", "a Verstappen b")] * 3 + [("a will stop b", "a will stop b")] * 4     # teacher usually agrees with live
    r = V.find_corrections(mixed)
    assert not r["apply"] and "need 80%" in r["rejected"][0][4]


def test_ordinary_single_words_are_staged_not_applied():
    samples = [("please open the pod", "please open the pad")] * 4 + [("turn to the left", "turn too the left")] * 4
    found = V.find_corrections(samples)
    assert [(h, m) for h, m, *_ in found["apply"]] == [("pod", "pad")]
    assert [(h, m) for h, m, *_ in found["staged"]] == [("to", "too")]


def test_contradicting_evidence_blocks_a_correction():
    samples = [("send it to amber", "send it to Ember")] * 3 + [("send it to amber", "send it to Umber")] * 3
    found = V.find_corrections(samples)
    assert not found["apply"] and "contradicted" in found["rejected"][0][4]


def test_insertions_deletions_apostrophes_and_long_rewrites_are_ignored():
    assert V.diff_pairs("hello", "hello there") == [] and V.diff_pairs("hello there", "hello") == []
    assert V.diff_pairs("dont go", "don't go") == []
    assert V.diff_pairs("a b c d e", "x y z w v") == []


def test_teacher_results_are_cached_and_apply_writes_the_vocabulary(vlog, tmp_path):
    import ember_stt_adapt as S
    for i in range(4):
        vlog.record(tone(), "what did max will stop do")
    calls = []

    def teacher(audio):
        calls.append(1)
        return "what did Max Verstappen do"

    samples = V.run_teacher(vlog, teacher, limit=100)
    assert len(samples) == 4 and len(calls) == 4
    V.run_teacher(vlog, teacher, limit=100)
    assert len(calls) == 4                                   # second run: nothing new to transcribe
    vocab = S.Vocabulary(str(tmp_path / "vocab.txt"))
    found = V.find_corrections(samples)
    out = V.apply_corrections([(h, m) for h, m, *_ in found["apply"]], vocab)
    assert out[0][2] == "added" and vocab.correct("is max will stop fast") == "is max Verstappen fast"
    assert V.apply_corrections([("will stop", "Verstappen")], vocab)[0][2] == "already there"


def test_staging_roundtrip_and_cli(vlog, tmp_path, monkeypatch, capsys):
    import ember_stt_adapt as S
    import voice_tune as T
    staged = str(tmp_path / "staged.txt")
    V.stage([("to", "too", 4, 1.0)], staged)
    V.stage([("to", "too", 4, 1.0)], staged)
    assert V.read_staged(staged) == [("to", "too")] and open(staged).read().count("to => too") == 1
    monkeypatch.setattr(V, "_log", vlog)
    monkeypatch.setattr(V, "STAGED_PATH", staged)
    monkeypatch.setattr(S, "_vocab", S.Vocabulary(str(tmp_path / "v.txt")))
    for _ in range(4):
        vlog.record(tone(), "what did max will stop do")
    ns = lambda **kw: _t.Namespace(**{**dict(learn=False, dry_run=False, learn_limit=50, teacher="small.en", apply_staged=False,
                                              voice_log_status=False, purge_voice_log=False), **kw}) if False else _t.SimpleNamespace(**{**dict(
        learn=False, dry_run=False, learn_limit=50, teacher="small.en", apply_staged=False, voice_log_status=False, purge_voice_log=False), **kw})
    assert T.learning_main(ns(voice_log_status=True)) == 0 and "4 clips" in capsys.readouterr().out
    maker = lambda: (lambda audio: "what did Max Verstappen do")
    assert T.learning_main(ns(learn=True, dry_run=True), make_teacher=maker) == 0
    assert "dry-run" in capsys.readouterr().out and "=>" not in open(str(tmp_path / "v.txt")).read().replace("# ", "").split("Verstappen")[-1]
    assert T.learning_main(ns(learn=True), make_teacher=maker) == 0
    assert "will stop => Verstappen" in open(str(tmp_path / "v.txt")).read()
    assert T.learning_main(ns(apply_staged=True)) == 0 and "too" in open(str(tmp_path / "v.txt")).read()
    assert not os.path.exists(staged)
    assert T.learning_main(ns(purge_voice_log=True)) == 0 and vlog.entries() == []


def test_session_logs_accepted_utterances_with_the_raw_transcript(vlog, monkeypatch):
    """The voice session hands ember_voice_learn the audio it transcribed and the pre-correction text."""
    import ember_voice as EV
    monkeypatch.setattr(V, "_log", vlog)
    stt = _t.SimpleNamespace(last_raw=lambda: "raw heard text")
    sess = EV.VoiceSession.__new__(EV.VoiceSession)
    sess._stt, sess._stt_audio = stt, tone(1.0)
    sess._learn_from("corrected text", "wake", 0.9)
    sess._learn_from("stop", "stop", 0.9)               # stop commands are not kept
    sess._learn_from("noisy", "wake", 0.2)              # noise-heavy clips are not kept
    assert [e["heard"] for e in vlog.entries()] == ["raw heard text"]
