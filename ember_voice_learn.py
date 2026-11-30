"""
ember_voice_learn.py — Ember learns how YOU sound from ordinary use, passively.

Whisper (base.en) can't be fine-tuned on a laptop, but a slower, more accurate model can act as a TEACHER. Every
utterance Ember accepts (your voice, past the speaker lock and the echo filter) is kept as a short clip together with
what the live model heard. Later, `python voice_tune.py --learn` re-transcribes those clips with small.en at beam 5 and
looks for mishearings that repeat. A repeated, confirmed mishearing becomes a line in data/stt_vocabulary.txt
("max will stop => Verstappen"), which the live model applies to every transcript from then on.

Safety rules (a wrong correction silently corrupts every future sentence, so the bar is high):
  * A correction is applied only when the SAME  heard => meant  pair shows up in at least MIN_CLIPS clips AND the
    teacher agreed (heard words replaced by the meant words) in at least MIN_AGREE of ALL the clips whose live
    transcript contains those heard words. A phrase the teacher usually leaves alone is not a mishearing.
  * A correction whose "heard" side is one ordinary English word ("will", "stop", "to") is never applied automatically:
    it is STAGED in data/stt_staged.txt for you to read, and applied only by `--apply-staged`.
  * Pure punctuation / capitalisation / number-format differences are ignored; so are insertions and deletions.
  * `--dry-run` shows everything it would do and changes nothing.

Privacy: the clips are your own voice. They stay on this machine in data/voice_log (git-ignored). EMBER_VOICE_LEARN=0
stops all recording; `python voice_tune.py --purge-voice-log` deletes every clip and the index. The log is capped at
MAX_CLIPS clips and MAX_AGE_DAYS days, oldest removed first.
"""
import difflib
import json
import os
import re
import threading
import time
import uuid
import wave
from collections import Counter, defaultdict

import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DIR = os.environ.get("EMBER_VOICE_LOG_DIR", os.path.join(_PROJECT_ROOT, "data", "voice_log"))
SAMPLE_RATE = 16000

ENABLED = os.environ.get("EMBER_VOICE_LEARN", "1").strip().lower() not in ("", "0", "off", "false", "no")
MAX_CLIPS = int(os.environ.get("EMBER_VOICE_LOG_MAX", "3000"))
MAX_AGE_DAYS = int(os.environ.get("EMBER_VOICE_LOG_DAYS", "60"))
MIN_SECONDS, MAX_SECONDS = 0.5, 20.0

MIN_CLIPS = 3          # the same heard => meant pair in at least this many clips ...
MIN_AGREE = 0.80       # ... and the teacher agreed in at least this share of ALL clips containing the heard words
MAX_PHRASE_WORDS = 3   # a correction replaces at most this many words (longer diffs are rewrites, not mishearings)

# Ordinary English words: a correction FROM one of these is staged for review rather than applied (too easy to turn
# "to" into something wrong everywhere). Deliberately a closed list, not a dictionary.
COMMON_WORDS = frozenset("""
a about above after again all also am an and any are as at back be because been before being between both but by can
could did do does done down each even every few for from get give go going good got had has have he her here him his
how i if in into is it its just know like look make many me more most my new no not now of off on one only or other our
out over people say see she should so some such take than that the their them then there these they thing think this
those through time to too two up us use very want was way we well were what when where which who why will with would
yes you your will stop tell show open close play call set turn start end next last first long little own right same
please thanks thank sir ember okay hello hey today tomorrow tonight morning evening night week day month year
""".split())

_WORD_RE = re.compile(r"[A-Za-z0-9']+")


def _words(text: str) -> "list[str]":
    return [w.lower() for w in _WORD_RE.findall(text or "")]


def _cased_words(text: str) -> "list[str]":
    return _WORD_RE.findall(text or "")


# ---------------------------------------------------------------------------------------------------------------------
# The log
# ---------------------------------------------------------------------------------------------------------------------

class VoiceLog:
    def __init__(self, directory: str = DEFAULT_DIR, enabled: bool = ENABLED, max_clips: int = MAX_CLIPS,
                 max_age_days: int = MAX_AGE_DAYS):
        self.dir = directory
        self.enabled = enabled
        self.max_clips = max_clips
        self.max_age_days = max_age_days
        self._lock = threading.Lock()
        self._writes_since_prune = 0

    # -- paths ----------------------------------------------------------------------------------------------------
    @property
    def index_path(self) -> str:
        return os.path.join(self.dir, "index.jsonl")

    @property
    def teacher_path(self) -> str:
        return os.path.join(self.dir, "teacher.json")

    # -- recording ------------------------------------------------------------------------------------------------
    def record(self, audio, heard: str) -> bool:
        """Keeps one accepted utterance. Never raises and never blocks the voice pipeline for long (a small WAV write);
        returns whether it was kept."""
        if not self.enabled or audio is None or not (heard or "").strip():
            return False
        try:
            audio = np.asarray(audio, dtype=np.float32)
            seconds = len(audio) / float(SAMPLE_RATE)
            if not (MIN_SECONDS <= seconds <= MAX_SECONDS):
                return False
            name = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}.wav"
            with self._lock:
                os.makedirs(self.dir, exist_ok=True)
                pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")
                with wave.open(os.path.join(self.dir, name), "wb") as w:
                    w.setnchannels(1)
                    w.setsampwidth(2)
                    w.setframerate(SAMPLE_RATE)
                    w.writeframes(pcm.tobytes())
                with open(self.index_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"file": name, "heard": heard.strip(), "ts": time.time(), "sec": round(seconds, 2)}) + "\n")
                self._writes_since_prune += 1
                if self._writes_since_prune >= 25:
                    self._writes_since_prune = 0
                    self._prune_locked()
            return True
        except Exception as e:
            print(f"[ember_voice_learn] couldn't keep a clip (non-fatal): {e}")
            return False

    # -- reading --------------------------------------------------------------------------------------------------
    def entries(self) -> "list[dict]":
        out = []
        try:
            with open(self.index_path, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        e = json.loads(line)
                    except ValueError:
                        continue
                    if os.path.exists(os.path.join(self.dir, e.get("file", ""))):
                        out.append(e)
        except OSError:
            pass
        return out

    def load_audio(self, entry: dict) -> np.ndarray:
        with wave.open(os.path.join(self.dir, entry["file"]), "rb") as w:
            raw = w.readframes(w.getnframes())
        return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0

    # -- housekeeping ---------------------------------------------------------------------------------------------
    def prune(self) -> int:
        with self._lock:
            return self._prune_locked()

    def _prune_locked(self) -> int:
        entries = self.entries()
        cutoff = time.time() - self.max_age_days * 86400
        keep = [e for e in entries if e.get("ts", 0) >= cutoff]
        keep = keep[-self.max_clips:]
        keep_files = {e["file"] for e in keep}
        removed = 0
        try:
            for name in os.listdir(self.dir):
                if name.endswith(".wav") and name not in keep_files:
                    try:
                        os.remove(os.path.join(self.dir, name))
                        removed += 1
                    except OSError:
                        pass
            tmp = self.index_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                for e in keep:
                    f.write(json.dumps(e) + "\n")
            os.replace(tmp, self.index_path)
        except OSError as e:
            print(f"[ember_voice_learn] prune failed (non-fatal): {e}")
        return removed

    def purge(self) -> int:
        """Deletes every clip, the index and the teacher cache. Returns how many clips were removed."""
        with self._lock:
            count = 0
            try:
                for name in os.listdir(self.dir):
                    if name.endswith(".wav"):
                        os.remove(os.path.join(self.dir, name))
                        count += 1
                for extra in (self.index_path, self.teacher_path):
                    if os.path.exists(extra):
                        os.remove(extra)
            except OSError as e:
                print(f"[ember_voice_learn] purge incomplete: {e}")
            return count

    def status(self) -> dict:
        entries = self.entries()
        teacher = self._teacher_cache()
        seconds = sum(e.get("sec", 0.0) for e in entries)
        return {"enabled": self.enabled, "dir": self.dir, "clips": len(entries), "minutes": round(seconds / 60.0, 1),
                "oldest": min((e["ts"] for e in entries), default=None), "newest": max((e["ts"] for e in entries), default=None),
                "teacher_done": sum(1 for e in entries if e["file"] in teacher), "cap": self.max_clips, "days": self.max_age_days}

    # -- teacher cache --------------------------------------------------------------------------------------------
    def _teacher_cache(self) -> dict:
        try:
            with open(self.teacher_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def save_teacher(self, cache: dict) -> None:
        try:
            os.makedirs(self.dir, exist_ok=True)
            tmp = self.teacher_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(cache, f)
            os.replace(tmp, self.teacher_path)
        except OSError as e:
            print(f"[ember_voice_learn] couldn't save the teacher cache: {e}")


_log = None
_log_lock = threading.Lock()


def get_log() -> VoiceLog:
    global _log
    with _log_lock:
        if _log is None:
            _log = VoiceLog()
        return _log


# ---------------------------------------------------------------------------------------------------------------------
# Finding mishearings: heard (live model) vs meant (teacher)
# ---------------------------------------------------------------------------------------------------------------------

def diff_pairs(heard: str, meant: str) -> "list[tuple[str, str]]":
    """The word-level replacements that turn `heard` into `meant`, as (heard phrase, meant phrase), lower-cased.
    Insertions and deletions are ignored, as are replacements longer than MAX_PHRASE_WORDS on either side."""
    a, b = _words(heard), _words(meant)
    b_cased = _cased_words(meant)
    pairs = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag != "replace":
            continue
        if not (1 <= i2 - i1 <= MAX_PHRASE_WORDS and 1 <= j2 - j1 <= MAX_PHRASE_WORDS):
            continue
        h, m = " ".join(a[i1:i2]), " ".join(b[j1:j2])
        if h.replace("'", "") == m.replace("'", ""):
            continue                                  # an apostrophe, not a mishearing
        # Keep the teacher's capitalisation ("Verstappen"), except for an ordinary word that merely opens the sentence.
        cased = " ".join(b_cased[j1:j2])
        if j1 == 0 and all(w in COMMON_WORDS for w in m.split()):
            cased = m
        pairs.append((h, cased))
    return pairs


def _contains(words: "list[str]", phrase: "list[str]") -> bool:
    n = len(phrase)
    return n > 0 and any(words[i:i + n] == phrase for i in range(len(words) - n + 1))


def find_corrections(samples: "list[tuple[str, str]]", min_clips: int = MIN_CLIPS, min_agree: float = MIN_AGREE) -> dict:
    """samples: [(heard_by_live_model, transcribed_by_teacher), ...].
    Returns {"apply": [(heard, meant, clips, agree)], "staged": [...], "rejected": [(heard, meant, clips, agree, why)]}."""
    pair_clips: Counter = Counter()
    casing: dict = defaultdict(Counter)
    for heard, meant in samples:
        seen = set()
        for h, m in diff_pairs(heard, meant):
            key = (h, m.lower())
            casing[key][m] += 1
            if key not in seen:
                seen.add(key)
                pair_clips[key] += 1
    result = {"apply": [], "staged": [], "rejected": []}
    # Several meant-sides for one heard phrase: only the most frequent can win, the rest are contradicting evidence.
    by_heard = defaultdict(list)
    for (h, m), n in pair_clips.items():
        by_heard[h].append((n, m))
    for h, options in by_heard.items():
        options.sort(reverse=True)
        n, m = options[0]
        hw = h.split()
        containing = [(lh, tm) for lh, tm in samples if _contains(_words(lh), hw)]
        agreed = sum(1 for lh, tm in containing if not _contains(_words(tm), hw))
        agree = agreed / len(containing) if containing else 0.0
        m = casing[(h, m)].most_common(1)[0][0]
        entry = (h, m, n, round(agree, 2))
        if n < min_clips:
            result["rejected"].append(entry + (f"only {n} clip(s), need {min_clips}",))
        elif agree < min_agree:
            result["rejected"].append(entry + (f"teacher agreed in {agree:.0%} of {len(containing)} clips, need {min_agree:.0%}",))
        elif len(options) > 1 and options[1][0] * 2 > n:
            result["rejected"].append(entry + (f"contradicted: also heard as '{options[1][1]}' in {options[1][0]} clips",))
        elif len(hw) == 1 and hw[0] in COMMON_WORDS:
            result["staged"].append(entry)
        else:
            result["apply"].append(entry)
    for bucket in result.values():
        bucket.sort(key=lambda e: -e[2])
    return result


# ---------------------------------------------------------------------------------------------------------------------
# Running the teacher
# ---------------------------------------------------------------------------------------------------------------------

STAGED_PATH = os.environ.get("EMBER_STT_STAGED", os.path.join(_PROJECT_ROOT, "data", "stt_staged.txt"))


def run_teacher(log: VoiceLog, transcribe, limit: int = 300, progress=None) -> "list[tuple[str, str]]":
    """Transcribes the newest not-yet-processed clips with `transcribe(audio)->text` (the teacher), caching results so a
    re-run only pays for new clips. Returns [(live_heard, teacher_text)] for every clip that has both."""
    cache = log._teacher_cache()
    entries = log.entries()
    todo = [e for e in entries if e["file"] not in cache][-limit:]
    for i, e in enumerate(todo, 1):
        try:
            cache[e["file"]] = (transcribe(log.load_audio(e)) or "").strip()
        except Exception as ex:
            print(f"[ember_voice_learn] teacher failed on {e['file']}: {ex}")
            continue
        if progress:
            progress(i, len(todo))
        if i % 20 == 0:
            log.save_teacher(cache)
    log.save_teacher(cache)
    return [(e["heard"], cache[e["file"]]) for e in entries if cache.get(e["file"])]


def stage(entries: list, path: "str | None" = None) -> None:
    """Writes review candidates as `heard => meant   # N clips, X% teacher agreement` (appended, no duplicates)."""
    if not entries:
        return
    path = path or STAGED_PATH
    existing = ""
    try:
        with open(path, "r", encoding="utf-8") as f:
            existing = f.read()
    except OSError:
        pass
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        if not existing:
            f.write("# Staged corrections — the heard side is an ordinary word, so Ember will NOT apply these on her own.\n"
                    "# Delete the lines you don't want, then run:  python voice_tune.py --apply-staged\n")
        for h, m, n, agree in entries:
            if re.search(rf"^{re.escape(h)}\s*=>\s*{re.escape(m)}\b", existing, re.IGNORECASE | re.MULTILINE):
                continue
            f.write(f"{h} => {m}   # {n} clips, teacher agreed {agree:.0%}\n")


def read_staged(path: "str | None" = None) -> "list[tuple[str, str]]":
    path = path or STAGED_PATH
    out = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            for raw in f:
                line = raw.split("#", 1)[0].strip()
                if "=>" in line:
                    h, m = (p.strip() for p in line.split("=>", 1))
                    if h and m:
                        out.append((h, m))
    except OSError:
        pass
    return out


def apply_corrections(pairs: "list[tuple[str, str]]", vocab) -> "list[tuple[str, str, str]]":
    """Writes each (heard, meant) to the vocabulary file unless an identical correction is already there."""
    results = []
    vocab.reload()
    try:
        with open(vocab.path, "r", encoding="utf-8") as f:
            current = f.read().lower()
    except OSError:
        current = ""
    for h, m in pairs:
        if re.search(rf"^\s*{re.escape(h.lower())}\s*=>\s*{re.escape(m.lower())}\s*$", current, re.MULTILINE):
            results.append((h, m, "already there"))
            continue
        results.append((h, m, vocab.add(term=m, heard=h)))
    return results
