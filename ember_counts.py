"""
ember_counts.py — "give me 10-15 topics" means at least 10.

Reported 2026-11-05: asked for 10-15 research-paper topics, Ember returned 7. A number the user states is a requirement,
not a suggestion, and models quietly stop early. Two layers handle it:

  1. skills/persona.md says so (the model is told a stated count is a requirement).
  2. This module is the backstop: after a reply, if the user asked for N items and the reply is a list that stopped
     short, ember_core makes ONE continuation call for just the missing items and appends them.

Deliberately narrow, so it can't misfire on ordinary talk:
  * the request must contain a stated count between MIN_COUNT and MAX_COUNT followed by a countable noun phrase
    ("10 topics", "12 research paper ideas") and a request verb (give/list/suggest/name/...) or "top N";
  * units of time/size/money ("10 minutes", "5 MB") are never counted;
  * "at most / up to / no more than / under N" are ceilings, not requirements, and are skipped;
  * the reply must already BE a list (numbered or bulleted lines) — prose answers are left alone;
  * spoken replies are skipped (reading out twenty items is not what anyone wants);
  * at most one continuation per reply: it fixes a shortfall, it never loops.
"""
import re

MIN_COUNT = 3
MAX_COUNT = 30

_NUM_WORDS = {"three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
              "twelve": 12, "fifteen": 15, "twenty": 20}
_NUM = r"(\d{1,2}|" + "|".join(_NUM_WORDS) + r")"
_RANGE = re.compile(rf"\b{_NUM}\s*(?:-|–|to|or)\s*{_NUM}\b", re.IGNORECASE)
_SINGLE = re.compile(rf"\b{_NUM}\b", re.IGNORECASE)
_VERB = re.compile(
    r"\b(?:give|list|suggest|name|brainstorm|write|generate|come\s+up\s+with|show|tell|recommend|provide|need|want|"
    r"find|pick|propose|draft|top|any)\b", re.IGNORECASE)
_CEILING = re.compile(r"\b(?:at\s+most|up\s+to|no\s+more\s+than|not\s+more\s+than|max(?:imum)?(?:\s+of)?|under|fewer\s+than|less\s+than|only)\s*$",
                      re.IGNORECASE)
_UNITS = {"minute", "minutes", "min", "mins", "hour", "hours", "hr", "hrs", "second", "seconds", "sec", "secs", "day", "days",
          "week", "weeks", "month", "months", "year", "years", "am", "pm", "percent", "mb", "kb", "gb", "kg", "km", "cm", "mm",
          "rupees", "dollars", "rs", "inr", "usd", "times", "x", "o'clock", "degrees", "marks", "lines", "words", "pages",
          "characters", "chars", "sentences", "paragraphs", "slides"}
_ITEM_LINE = re.compile(r"^\s*(?:\d{1,2}[.)]|[-*•])\s+\S")
_NUMBERED_LINE = re.compile(r"^\s*\d{1,2}[.)]\s+\S")


def _to_int(token: str) -> int:
    t = token.lower()
    return _NUM_WORDS[t] if t in _NUM_WORDS else int(t)


def _noun_after(message: str, end: int) -> bool:
    """True when the words right after the number look like a countable noun phrase (not a unit)."""
    words = re.findall(r"[A-Za-z']+", message[end:end + 60])[:4]
    if not words or words[0].lower() in _UNITS:
        return False
    return any(len(w) > 3 and w.lower().endswith("s") and w.lower() not in _UNITS for w in words[:4]) or \
        words[0].lower() in {"more", "different", "such", "good", "best", "new", "unique", "interesting", "possible"}


def requested_count(message: str) -> "int | None":
    """The minimum number of items the message asks for, or None when it asks for no particular count."""
    text = (message or "").strip()
    if not text or not _VERB.search(text):
        return None
    for m in _RANGE.finditer(text):
        lo, hi = _to_int(m.group(1)), _to_int(m.group(2))
        if lo < hi and MIN_COUNT <= lo and hi <= MAX_COUNT and _noun_after(text, m.end()) \
                and not _CEILING.search(text[:m.start()]):
            return lo                       # "10-15 topics": ten is the floor
    for m in _SINGLE.finditer(text):
        n = _to_int(m.group(1))
        if not (MIN_COUNT <= n <= MAX_COUNT) or not _noun_after(text, m.end()):
            continue
        if _CEILING.search(text[:m.start()]):
            continue
        return n
    return None


def count_items(reply: str) -> int:
    """How many list items the reply has: numbered lines if there are any, otherwise bulleted lines."""
    lines = (reply or "").splitlines()
    numbered = sum(1 for ln in lines if _NUMBERED_LINE.match(ln))
    if numbered:
        return numbered
    return sum(1 for ln in lines if _ITEM_LINE.match(ln))


def shortfall(message: str, reply: str) -> "tuple[int, int] | None":
    """(have, want) when the user asked for a count, the reply is a list, and it stopped short; else None."""
    want = requested_count(message)
    if want is None:
        return None
    have = count_items(reply)
    if have == 0 or have >= want:
        return None
    return have, want


def continuation_prompt(have: int, want: int) -> str:
    return (
        f"[system] The user asked for at least {want} items and your list stopped at {have}. Continue the list: write ONLY "
        f"the additional items, numbered from {have + 1}, until there are at least {want} in total. No preamble, no "
        "closing remarks, and do not repeat or rephrase any earlier item. Keep the same style and level of detail.")


def clean_continuation(text: str) -> str:
    """Drops chatter a model adds despite instructions (a preamble line before the first item)."""
    lines = (text or "").strip().splitlines()
    while lines and not _ITEM_LINE.match(lines[0]) and not lines[0].strip() == "":
        lines.pop(0)
    return "\n".join(lines).strip()
