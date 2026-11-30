# Ember's tool-calling brain (workstream A)

## What changed
Ember used to decide what you meant with regexes and only asked the model when no regex fired. Now the **model reads the
message, picks the tool, and Ember runs it for real**, then the model answers from the real result.

    message -> tool pre-filter (embeddings) -> model step -> run tools -> real results back -> model step -> reply

Files: `ember_agent.py` (loop, honesty guard, tool selection, working state), `ember_agent_tools.py` (45 tools),
`llm_client.chat_step()` (native function-calling + streaming on Gemini and Cerebras/Groq/NVIDIA/Mistral),
`ember_core.process_turn` (routing), `agent_check.py` (live verification).

## What still never touches the model (instant, free, works offline)
stop/interrupt, time/date/day, status/diagnose, clear context/new conversation, `terminate`, `lights out`,
cancel-shutdown, answers to "which one?", speech-teaching commands. Also unchanged: questions that need current
information keep their evidence-first search pipeline; messages with attachments stay plain chat.

## The rules the loop enforces
* **No "Done" without a real tool result.** A reply claiming an action was completed, when nothing that changes anything
  ran successfully this turn, gets one chance to call the tool; if it still claims it, the claim is replaced by
  "I haven't actually done that". A tool that failed can't be reported as a success. (Questions like "did you set it?"
  are exempt.)
* **Ambiguity is a question.** `ask_user` ends the turn with one short question; never a guess for deletes/changes.
* **"It / that / the second one"** resolve against a "Recent actions" block built from what tools really returned.
* **Every existing safety rule still applies**: the model's tool calls go through the same handlers, guards,
  confirmation gate (destructive tools), protected paths and "won't guess between two matches" as before.
* Bounded: 6 model steps per turn, repeated identical mutating calls refused, provider timeouts as before.

## Fallbacks
No tool-calling model reachable (no Gemini / fallback key, all tiers failing) -> that turn runs through the old
regex-first pipeline exactly as before. `EMBER_AGENT=0` turns the new brain off entirely.

## Verify on your machine
    python -m pytest -q tests            # 5 failures are the same ones that failed before this change
    python agent_check.py                # each tier: tool call, round trip, plain chat, with latencies
    python agent_check.py --turn         # three real turns on scratch data
Watch the console: `[ember_agent] offering N tools`, `step k: tool(...) -> ok/FAILED`, `agent turn: ... Xs`.

## Not verified live (no access to Google/Cerebras/Groq from where this was built)
Gemini 3 function-calling with streaming and thought signatures, SSE tool-call deltas on Cerebras/Groq, and real latency.
Everything was tested against realistic fake payloads; `agent_check.py` is the real test. If a tier FAILs it, the
console line shows why and the next tier (or the old pipeline) takes over.

## Quota note
A tool turn costs 2 model requests (decide + answer); a chat turn costs 1. Gemini free tier counts both.

## Next (unchanged order)
B files by bare name + trash/undo + xlsx reading, C Telegram, D proactive engine.

---

# Re-applied in the same drop (2026-11-12)

The Nov 7/9 patches (xlsx reading, answer counts, voice learning) were not in GitHub main and the original files were not
kept anywhere, so they were REBUILT from the logged spec, not restored byte for byte. The KaTeX maths rendering patch
was already in main (nothing to do). `pip install openpyxl==3.1.5` (added to requirements.txt).

* **Spreadsheets** (`ember_attachments.py`): `.xlsx`/`.xlsm` are read as text, every sheet, 150 rows x 30 columns each,
  with an honest "showing the first N of M rows/columns" note. Old `.xls` is explained, not guessed. A formula with no
  saved result reads as empty (files saved by Excel carry the results).
* **New-conversation ghost** (`ember_conversation.py`): "New conversation" now clears attachments and their warm context.
* **Answer counts** (`ember_counts.py`, persona rule, hooks in all three reply paths): "10-15 topics" means at least 10;
  a list that stops short gets ONE continuation call for the missing items. Skipped for spoken replies, prose, ceilings
  ("up to 10") and units ("10 minutes").
* **Passive voice learning** (`ember_voice_learn.py`, `voice_tune.py`): accepted utterances are kept in `data/voice_log`
  (your voice only; cap 3000 clips / 60 days; `EMBER_VOICE_LEARN=0` stops it).
      python voice_tune.py --voice-log-status
      python voice_tune.py --learn --dry-run     # small.en beam-5 teacher; shows what it would apply/stage
      python voice_tune.py --learn               # applies only mishearings seen in 3+ clips with 80%+ teacher agreement
      python voice_tune.py --apply-staged        # after you review data/stt_staged.txt
      python voice_tune.py --purge-voice-log
  An ordinary English word on the heard side ("to", "will") is staged for your review, never applied automatically.
  Not tested with real audio or a real small.en run: do a `--dry-run` first and read what it proposes.
