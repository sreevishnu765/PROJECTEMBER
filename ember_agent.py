"""
ember_agent.py — Ember's tool-calling brain.

Until now Ember decided what a message MEANT with regexes, and only fell through to the language model when no regex
fired. That is why she felt like a tool: anything phrased in a way no pattern anticipated ("push my dentist thing to
after lunch", "get rid of that spreadsheet") either hit the wrong handler or became plain chat, and the model then
cheerfully answered "Done, sir" about something that never happened.

This module turns it around. The MODEL reads the message, decides which of Ember's capabilities (tools) to use, and
Ember executes them for real:

    message -> pick candidate tools (embedding pre-filter) -> model step -> run the tools it asked for -> feed the real
    results back -> model step -> ... -> final reply

What stays deterministic (decided in ember_core.py, not here): stop/interrupt, wake, time/date, confirmations and the
whole-utterance power words — plus the old regex-first pipeline as the offline fallback when no tool-calling model is
reachable.

The rules this loop enforces, because a personal assistant is only worth having if she is honest:
  * No "Done" without a real tool result. A reply that claims an action was completed, when no tool that changes
    anything ran successfully this turn, is caught: the model gets one chance to actually call the tool (or say it
    can't); if it still claims it, the claim is replaced by a plain statement that nothing was done.
  * A failed tool call is never reported as a success.
  * Ambiguity is a question, not a guess: the ask_user tool ends the turn with one short question.
  * "That file"/"it"/"the second one" are resolved against what Ember actually just did (the working state block),
    not guessed.
  * Bounded: a fixed number of steps per turn, repeated identical mutating calls are refused, and every provider call
    has its own timeout in llm_client.

This module knows nothing about ember_core or any provider: the model step (`step_fn`, normally llm_client.chat_step),
the tools (ember_agent_tools.py) and the callbacks are all passed in, which is also what makes the loop testable with a
scripted fake model.
"""

import json
import math
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

MAX_STEPS = 6                 # model steps per turn (each tool round-trip is one)
MAX_CALLS_PER_STEP = 4        # a model asking for more tool calls than this in one step is almost certainly looping
MAX_TOOL_RESULT_CHARS = 2500  # what the model sees of one tool's output
DEFAULT_CANDIDATES = 10       # top-k tools by similarity, before group expansion and the always-on set
MAX_OFFERED = 20              # hard cap on tool schemas sent in one request


# ---------------------------------------------------------------------------------------------------------------------
# Tool model
# ---------------------------------------------------------------------------------------------------------------------

@dataclass
class ToolOutcome:
    ok: bool
    text: str
    ends_turn: bool = False                       # the text IS the reply (ask_user)
    grounded: bool = False                        # real web evidence came back
    refs: dict = field(default_factory=dict)      # things later turns may point at: {"file": path, ...}


@dataclass
class AgentContext:
    """What a tool may need beyond its own arguments."""
    conversation: object = None
    cancel_check: Optional[Callable[[], bool]] = None
    last_reply: Optional[str] = None


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict                              # JSON schema, type=object
    run: Callable[[dict, AgentContext], ToolOutcome]
    examples: tuple = ()                          # phrasings a person would use; embedded with the description
    mutating: bool = False                        # changes something outside the conversation
    core: bool = False                            # always offered, whatever the message looks like
    group: str = ""                               # siblings are offered together (reminders, calendar, files, ...)
    status: str = ""                              # transient "working on it" note shown while it runs


def schema(properties: dict, required: tuple = ()) -> dict:
    out = {"type": "object", "properties": properties}
    if required:
        out["required"] = list(required)
    return out


def string(description: str, enum: "tuple | None" = None) -> dict:
    node = {"type": "string", "description": description}
    if enum:
        node["enum"] = list(enum)
    return node


def integer(description: str) -> dict:
    return {"type": "integer", "description": description}


_FAILURE_RE = re.compile(
    r"^\s*(?:i\s+(?:couldn'?t|could\s+not|can'?t|cannot|didn'?t|did\s+not|don'?t|do\s+not|wasn'?t\s+able|was\s+unable|need|am\s+not)\b"
    r"|couldn'?t\b|can'?t\b|cannot\b|unable\b|failed\b|error\b|no\s+(?:such|matching|active|stored|file|reminder|event|plan|memor)"
    r"|nothing\b|not\s+found\b|sorry\b|that\s+(?:didn'?t|did\s+not)\b|understood,\s+sir\s+—\s+'[^']*'\s+was\s+not\s+confirmed"
    r"|a\s+few\s+\w+\s+match|which\s+one\b|did\s+you\s+mean\b)"
    r"|failed\s+unexpectedly|nothing\s+was\s+(?:done|set|changed|cancelled|scheduled|moved|deleted)"
    r"|\bwas\s+not\s+confirmed\b|\bwon'?t\s+guess\b|\bisn'?t\s+an?\s+(?:file|directory|folder)\b"
    r"|\bonly\s+(?:supported|set\s+up|wired\s+up)\b|\bneeds\s+the\s+cloud\b|\bthere'?s\s+nothing\s+to\b|\bnothing\s+to\s+(?:undo|cancel)\b"
    r"|\bno\s+shutdown\s+of\s+mine\b|\bcouldn'?t\s+(?:reach|find|make)\b",
    re.IGNORECASE,
)


def looks_failed(text: str) -> bool:
    """Existing handlers return plain sentences, not status codes. This reads the sentence the way a person would:
    did it say it could NOT do the thing, needs a choice made, or that nothing happened? Used only by the honesty
    guard — the model always sees the full original text and can report it exactly."""
    return bool(_FAILURE_RE.search((text or "").strip()))


# ---------------------------------------------------------------------------------------------------------------------
# Choosing which tools to offer
# ---------------------------------------------------------------------------------------------------------------------

def _cosine(a: list, b: list) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class Toolbox:
    """All of Ember's tools, plus the semantic pre-filter that picks the few worth showing the model for one message.

    Offering every tool every time works, but costs prompt tokens (latency) and gives a small model more chances to
    pick the wrong one. The index embeds each tool's description and example phrasings once (the local fastembed
    model — no network), then ranks them against each message. If embeddings aren't available the whole set is
    offered: slower and a bit less sharp, never broken."""

    def __init__(self, specs: list, embed_fn: Optional[Callable] = None):
        names = [s.name for s in specs]
        if len(set(names)) != len(names):
            dupes = sorted({n for n in names if names.count(n) > 1})
            raise ValueError(f"duplicate tool names: {dupes}")
        self._specs = {s.name: s for s in specs}
        self._order = names
        self._embed = embed_fn
        self._vectors: dict = {}      # name -> (vector, source_tag)
        self._ready = False
        self._lock = threading.Lock()

    # -- lookup -----------------------------------------------------------------------------------------------------
    def get(self, name: str) -> "ToolSpec | None":
        return self._specs.get(name)

    def all(self) -> list:
        return [self._specs[n] for n in self._order]

    def names(self) -> list:
        return list(self._order)

    @property
    def ready(self) -> bool:
        return self._ready

    # -- the index --------------------------------------------------------------------------------------------------
    @staticmethod
    def _card(spec: ToolSpec) -> str:
        return f"{spec.name.replace('_', ' ')}. {spec.description} " + " ".join(spec.examples)

    def build_index(self) -> bool:
        """Embeds every tool card. Safe to call repeatedly and from a background thread; returns readiness."""
        if self._embed is None:
            return False
        with self._lock:
            if self._ready:
                return True
            vectors = {}
            for spec in self.all():
                try:
                    out = self._embed(self._card(spec))
                except Exception as e:
                    print(f"[ember_agent] tool index: embedding failed for {spec.name} ({e}); using all tools instead.")
                    return False
                if not out:
                    print("[ember_agent] tool index: no embedding backend available; offering all tools instead.")
                    return False
                vectors[spec.name] = out
            self._vectors = vectors
            self._ready = True
            print(f"[ember_agent] tool index ready ({len(vectors)} tools).")
            return True

    def rank(self, message: str, limit: int) -> list:
        """Tool names most similar to `message`, best first; [] when the index isn't usable."""
        if not self._ready or self._embed is None:
            return []
        try:
            out = self._embed(message)
        except Exception:
            return []
        if not out:
            return []
        vec, source = out
        scored = []
        for name, (tvec, tsource) in self._vectors.items():
            if tsource != source:       # never compare vectors from different embedding models
                continue
            scored.append((_cosine(vec, tvec), name))
        scored.sort(reverse=True)
        return [n for _, n in scored[:limit]]

    def select(self, message: str, recent_tools: "list | None" = None, k: int = DEFAULT_CANDIDATES) -> list:
        """The tools to offer for `message`: always-on core tools, the top-k by similarity, the siblings of the top
        few (asking about a reminder should also offer cancel/list), and whatever was just used (so "do that again"
        and "no, make it 6pm" still have their tool). Falls back to everything when the index isn't ready."""
        ranked = self.rank(message, k)
        if not ranked:
            return self.all()[:MAX_OFFERED] if len(self._order) > MAX_OFFERED else self.all()
        chosen: list = []

        def add(name: str) -> None:
            if name in self._specs and name not in chosen:
                chosen.append(name)

        for spec in self.all():
            if spec.core:
                add(spec.name)
        for name in ranked:
            add(name)
        top_groups = {self._specs[n].group for n in ranked[:3] if self._specs[n].group}
        for spec in self.all():
            if spec.group in top_groups:
                add(spec.name)
        for name in (recent_tools or []):
            add(name)
        return [self._specs[n] for n in chosen[:MAX_OFFERED]]


def tool_schema(spec: ToolSpec) -> dict:
    return {"name": spec.name, "description": spec.description, "parameters": spec.parameters}


# ---------------------------------------------------------------------------------------------------------------------
# Working state — what Ember just did, so "that" and "it" mean something
# ---------------------------------------------------------------------------------------------------------------------

_PATH_RE = re.compile(r"(?:[A-Za-z]:\\|/(?:home|Users|mnt)/)[^\n\"'<>|?*]+?(?=(?:[.,;)]?\s|$|[\"']))")


def extract_refs(tool_name: str, args: dict, text: str) -> dict:
    """Pulls the things a later message might point at out of one tool run."""
    refs: dict = {}
    paths = _PATH_RE.findall(text or "")
    if paths:
        refs["file"] = paths[-1].strip()
        refs["files"] = " | ".join(p.strip() for p in paths[:5])
    if tool_name in ("create_reminder", "set_timer", "list_reminders", "cancel_reminder"):
        refs["reminder"] = (args.get("message") or args.get("label") or args.get("which") or "")[:80]
    if tool_name in ("add_calendar_event", "check_calendar", "cancel_calendar_event", "reschedule_calendar_event"):
        refs["calendar_event"] = (args.get("title") or "")[:80]
    if tool_name in ("note_plan", "when_is_plan", "remove_plan", "move_plan", "list_plans"):
        refs["plan"] = (args.get("title") or "")[:80]
    return refs


def render_working_context(conversation, now: "float | None" = None) -> str:
    """The "what I just did" block that goes into the system prompt. Empty when nothing has happened yet."""
    if conversation is None:
        return ""
    trace, refs = conversation.snapshot_agent_state()
    if not trace:
        return ""
    now = now if now is not None else time.time()
    lines = ["Recent actions this conversation (most recent last) — use these to resolve 'it', 'that', 'the second one':"]
    for t in trace[-8:]:
        args = ", ".join(f"{k}={str(v)[:60]!r}" for k, v in (t.get("args") or {}).items())
        age = int(now - t.get("at", now))
        when = f"{age}s ago" if age < 120 else f"{age // 60}m ago"
        lines.append(f"- {t['tool']}({args}) -> {'ok' if t.get('ok') else 'FAILED'} ({when}): {t.get('summary', '')[:200]}")
    shown = {k: v for k, v in refs.items() if k in ("file", "files", "reminder", "calendar_event", "plan") and v}
    if shown:
        lines.append("Last referenced: " + "; ".join(f"{k} = {v}" for k, v in shown.items()))
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------------------------------
# The honesty guard
# ---------------------------------------------------------------------------------------------------------------------

# First-person completion claims. Deliberately about DOING something to the person's stuff, not about answering.
_CLAIM_RE = re.compile(
    r"\b(?:"
    r"done|all\s+set|sorted|taken\s+care\s+of|consider\s+it\s+(?:done|handled)"
    r"|i(?:'ve|\s+have)\s+(?:now\s+)?(?:set|added|created|scheduled|cancel+ed|removed|deleted|moved|renamed|saved|stored|updated|"
    r"opened|launched|started|stopped|sent|booked|put|noted|logged|trashed|restored|undone|exported|downloaded|queued|played)"
    r"|(?:has|have)\s+been\s+(?:set|added|created|scheduled|cancel+ed|removed|deleted|moved|renamed|saved|stored|updated|"
    r"opened|launched|booked|noted|trashed|restored|exported|downloaded)"
    r"|(?:reminder|timer|event|meeting|appointment|plan|file|folder|memory|entry)\s+(?:is\s+|has\s+been\s+)?"
    r"(?:set|added|created|scheduled|cancel+ed|removed|deleted|moved|renamed|saved|updated|gone)"
    r"|(?:i'?ll|i\s+will)\s+remind\s+you"
    r")\b",
    re.IGNORECASE,
)

HONEST_NOTHING_DONE = (
    "I haven't actually done that, sir — I didn't run anything, so nothing has changed. "
    "Say it once more and I'll try properly, or tell me if I've misunderstood."
)


def claims_completion(text: str) -> bool:
    return bool(_CLAIM_RE.search((text or "")[:400]))


def is_question(message: str) -> bool:
    return (message or "").strip().endswith("?")


# ---------------------------------------------------------------------------------------------------------------------
# The loop
# ---------------------------------------------------------------------------------------------------------------------

@dataclass
class ToolRun:
    name: str
    args: dict
    ok: bool
    text: str
    mutating: bool
    grounded: bool = False


@dataclass
class AgentResult:
    text: str
    model: str = ""
    source: str = ""
    runs: list = field(default_factory=list)
    grounded: bool = False
    steps: int = 0
    cancelled: bool = False
    error: Optional[str] = None
    started: bool = True              # False: nothing happened and nothing was said — caller may use another path
    ended_by: str = "final"           # final | ask_user | max_steps | guard
    guard: Optional[str] = None       # which guard (if any) rewrote or retried the reply


def _coerce_args(spec: ToolSpec, raw: dict) -> "tuple[dict, Optional[str]]":
    """Keeps only declared arguments, makes scalars the declared type, reports missing required ones."""
    props = (spec.parameters or {}).get("properties") or {}
    if "_error" in (raw or {}):
        return {}, f"the arguments for {spec.name} could not be read ({raw['_error']})"
    args = {}
    for key, val in (raw or {}).items():
        if key not in props or val is None:
            continue
        kind = props[key].get("type")
        if kind == "string":
            val = str(val).strip()
            if not val:
                continue
        elif kind == "integer":
            try:
                val = int(float(val))
            except (TypeError, ValueError):
                return {}, f"{key} must be a whole number"
        args[key] = val
    missing = [r for r in (spec.parameters or {}).get("required", []) if r not in args]
    if missing:
        return args, f"missing required argument(s): {', '.join(missing)}"
    return args, None


def _status_for(spec: ToolSpec) -> str:
    return spec.status or "Working on that, sir..."


def run_agent(
    user_input: str,
    *,
    toolbox: Toolbox,
    step_fn: Callable,
    system_prompt: str,
    history: list,
    conversation=None,
    stream_callback: Optional[Callable] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    last_reply: Optional[str] = None,
    max_steps: int = MAX_STEPS,
) -> AgentResult:
    """Runs one turn of the loop. `step_fn(messages, tools, system_prompt, stream_callback, cancel_check)` returns an
    object with .text, .tool_calls (each .id/.name/.args/.native_id), .raw, .source, .model, .error, .cancelled —
    llm_client.chat_step is the real one. stream_callback(text, kind="text"|"status") matches process_turn's contract.

    If the very first model step cannot run at all (no tool-calling backend), the exception propagates and the caller
    uses its non-agent path: nothing has been said or done yet, so that is safe."""
    ctx = AgentContext(conversation=conversation, cancel_check=cancel_check, last_reply=last_reply)

    recent = []
    if conversation is not None:
        trace, _ = conversation.snapshot_agent_state()
        recent = [t["tool"] for t in trace[-3:]]
    offered = toolbox.select(user_input, recent_tools=recent)
    tools = [tool_schema(s) for s in offered]
    print(f"[ember_agent] offering {len(tools)}/{len(toolbox.names())} tools: {', '.join(s.name for s in offered)}")

    messages: list = []
    for turn in history or []:
        if turn.get("role") in ("user", "assistant") and turn.get("content"):
            messages.append({"role": turn["role"], "content": turn["content"]})
    messages.append({"role": "user", "content": user_input})

    result = AgentResult(text="")
    delivered: list = []                      # every piece of reply text that reached the person

    def emit_text(delta: str) -> None:
        if stream_callback is None or not delta:
            return
        try:
            stream_callback(delta)
        except Exception as e:
            print(f"[ember_agent] stream callback failed (non-fatal): {e}")

    def emit_status(text: str) -> None:
        if stream_callback is None:
            return
        try:
            stream_callback(text, "status")
        except Exception as e:
            print(f"[ember_agent] status callback failed (non-fatal): {e}")

    seen_mutations: dict = {}
    corrected_once = False
    tools_exhausted = False

    for step in range(1, max_steps + 1):
        if cancel_check is not None and cancel_check():
            result.cancelled = True
            break

        # Text in later steps must not run into earlier text on screen.
        gap_needed = bool("".join(delivered).strip())
        first_delta = [True]

        def step_stream(delta: str, _gap=gap_needed, _first=first_delta) -> None:
            if _first[0] and _gap:
                emit_text("\n\n")
            _first[0] = False
            emit_text(delta)
            delivered.append(delta)

        try:
            out = step_fn(messages, [] if tools_exhausted else tools, system_prompt,
                          step_stream if stream_callback is not None else None, cancel_check)
        except Exception as e:
            if step == 1 and not delivered:
                raise
            result.error = f"{e}"
            result.ended_by = "final"
            break
        result.steps = step
        result.model, result.source = out.model, out.source
        if out.cancelled:
            result.cancelled = True
            break
        if out.error:
            result.error = out.error
            result.text = out.text or "".join(delivered)
            result.ended_by = "final"
            return _finish(result, delivered)

        calls = list(out.tool_calls or [])[:MAX_CALLS_PER_STEP]
        if stream_callback is None and out.text:
            delivered.append(out.text)

        if not calls:
            text = out.text
            # ---- honesty guard -------------------------------------------------------------------------------
            did_mutate_ok = any(r.mutating and r.ok for r in result.runs)
            mutated_failed = [r for r in result.runs if r.mutating and not r.ok]
            if claims_completion(text) and not is_question(user_input):
                if not did_mutate_ok and mutated_failed:
                    # Tried, failed, and now claims success: say what actually happened.
                    result.guard = "claimed_success_after_failure"
                    replacement = (f"That didn't go through, sir — {mutated_failed[-1].text.strip()}")
                    return _replace_reply(result, delivered, replacement, stream_callback)
                if not did_mutate_ok and not mutated_failed:
                    if not corrected_once and step < max_steps:
                        corrected_once = True
                        result.guard = "retry_claim_without_tool"
                        print("[ember_agent] guard: claimed completion without running a tool — asking the model to act or say it can't.")
                        _discard_streamed(delivered, stream_callback)
                        messages.append({"role": "assistant", "content": text})
                        messages.append({"role": "user", "content": (
                            "[system] You said that was done, but no tool was run, so nothing has changed. "
                            "Either call the right tool now, or tell the user plainly that you can't do it or "
                            "that you need something from them. Do not claim anything is done unless a tool "
                            "returned success.")})
                        continue
                    result.guard = "claimed_without_tool"
                    return _replace_reply(result, delivered, HONEST_NOTHING_DONE, stream_callback)
            result.text = text if text else "".join(delivered)
            result.ended_by = "final"
            return _finish(result, delivered)

        # ---- tool calls --------------------------------------------------------------------------------------
        messages.append({
            "role": "assistant", "content": out.text or "",
            "tool_calls": [{"id": c.id, "name": c.name, "args": c.args} for c in calls],
            "raw": out.raw,
        })
        emit_status(_status_for(toolbox.get(calls[0].name) or ToolSpec("", "", {}, None)))
        ended_text = None
        for c in calls:
            spec = toolbox.get(c.name)
            if spec is None:
                outcome = ToolOutcome(False, f"There is no tool called '{c.name}'. Available: {', '.join(toolbox.names()[:40])}.")
                run = ToolRun(c.name, c.args, False, outcome.text, False)
            else:
                args, problem = _coerce_args(spec, c.args)
                key = (spec.name, json.dumps(args, sort_keys=True, default=str))
                if problem:
                    outcome = ToolOutcome(False, f"Not run: {problem}. Ask the user for what is missing, or call it again with the full arguments.")
                elif spec.mutating and key in seen_mutations:
                    outcome = ToolOutcome(False, "Not run: the exact same action was already performed this turn.")
                else:
                    try:
                        outcome = spec.run(args, ctx)
                    except Exception as e:     # a bug in one tool must not take the turn down
                        outcome = ToolOutcome(False, f"{spec.name} failed unexpectedly: {e}")
                    if spec.mutating:
                        seen_mutations[key] = True
                run = ToolRun(spec.name, args if not problem else c.args, outcome.ok, outcome.text, spec.mutating, outcome.grounded)
                if conversation is not None:
                    try:
                        conversation.record_agent_run(
                            {"tool": spec.name, "args": dict(args), "ok": outcome.ok, "summary": " ".join((outcome.text or "").split())[:300], "at": time.time()},
                            refs=extract_refs(spec.name, args, outcome.text) if outcome.ok else None,
                        )
                    except Exception as e:
                        print(f"[ember_agent] couldn't record working state (non-fatal): {e}")
            result.runs.append(run)
            result.grounded = result.grounded or run.grounded
            print(f"[ember_agent] step {step}: {run.name}({json.dumps(run.args, default=str)[:160]}) -> {'ok' if run.ok else 'FAILED'}")
            body = (outcome.text or "").strip() or "(no output)"
            if len(body) > MAX_TOOL_RESULT_CHARS:
                body = body[:MAX_TOOL_RESULT_CHARS] + " …[truncated]"
            messages.append({
                "role": "tool", "id": c.id, "name": c.name, "native_id": getattr(c, "native_id", None),
                "content": body if (outcome.ok or spec is None or not spec.mutating) else f"FAILED: {body}",
            })
            if outcome.ends_turn:
                ended_text = outcome.text
                break
        if ended_text is not None:
            result.text = ended_text
            result.ended_by = "ask_user"
            if stream_callback is not None:
                if "".join(delivered).strip():
                    emit_text("\n\n")
                emit_text(ended_text)
                delivered.append(ended_text)
            return _finish(result, delivered, final_text=ended_text)
        if step == max_steps - 1:
            tools_exhausted = True        # the last step must be an answer, not another tool call

    # ---- ran out of steps (or was cancelled / errored) ----------------------------------------------------------
    if result.cancelled:
        result.text = "".join(delivered) or "Cancelled, sir."
        result.ended_by = "final"
        return _finish(result, delivered)
    if not "".join(delivered).strip():
        result.text = _summarise_runs(result.runs)
        result.ended_by = "max_steps"
        if stream_callback is not None and result.text:
            emit_text(result.text)
            delivered.append(result.text)
    else:
        result.text = "".join(delivered)
        result.ended_by = "max_steps"
    return _finish(result, delivered)


def _summarise_runs(runs: list) -> str:
    """Last resort when the model never produced a closing reply: report what the tools actually returned."""
    if not runs:
        return "I couldn't work out what to do with that, sir."
    parts = []
    for r in runs[-3:]:
        parts.append((r.text or "").strip().splitlines()[0] if (r.text or "").strip() else f"{r.name}: no output")
    return " ".join(parts)


def _discard_streamed(delivered: list, stream_callback) -> None:
    """A reply that is about to be retried was already streamed to the screen. The transport has no 'unsend', so the
    retry's text follows it after a clear break; the discarded text is dropped from what gets stored."""
    delivered.clear()


def _replace_reply(result: AgentResult, delivered: list, replacement: str, stream_callback) -> AgentResult:
    """The model's closing text claimed something that did not happen. Whatever was streamed stays on screen (it
    cannot be unsent), so the correction follows it clearly; what is STORED and returned is the correction only."""
    if stream_callback is not None:
        try:
            if "".join(delivered).strip():
                stream_callback("\n\n— Correction, sir: " + replacement)
            else:
                stream_callback(replacement)
        except Exception as e:
            print(f"[ember_agent] stream callback failed (non-fatal): {e}")
    result.text = replacement
    result.ended_by = "guard"
    delivered.clear()
    return _finish(result, delivered, final_text=replacement)


def _finish(result: AgentResult, delivered: list, final_text: "str | None" = None) -> AgentResult:
    if final_text is not None:
        result.text = final_text
    elif not result.text:
        result.text = "".join(delivered)
    return result
