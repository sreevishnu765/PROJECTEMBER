"""
ember_agent_tools.py — the tools the model can call.

Two kinds:

  * Registry tools. Ember's existing capabilities (reminders, calendar, plans, files, apps, power, Spotify, PDF ...)
    already have tested handlers in ember_core.py behind regexes. Rather than rewrite them, each one is exposed to the
    model as a structured tool (name, description, typed arguments). When the model calls it, the arguments are
    rendered into the one canonical sentence that tool's handler understands and run through the SAME handler,
    confirmation gate and guard as before — so every safety rule (destructive-tool confirmation, protected paths,
    "won't guess between two matches") applies unchanged. The model chooses the tool and fills the arguments; it never
    gets a path around the handlers.

  * Direct tools. New capabilities with no regex history: remember / update / recall memory, web search, date and
    time helpers, system status, and ask_user (ask one clarifying question instead of guessing).

build_toolbox(core) takes the ember_core module so every call reads live module state (stores, registry, memory) at
call time — the same objects the regex path uses, and monkeypatchable in tests.
"""

import re
from datetime import datetime

import ember_agent as A
from ember_agent import ToolOutcome, ToolSpec, schema, string, integer


def _s(**kw):
    return kw


def build_toolbox(core) -> A.Toolbox:
    specs: list = []

    # ---- helpers ----------------------------------------------------------------------------------------------------
    def registry_tool(name, group, description, properties, required, render, expect, examples=(), mutating=True, status="", core_tool=False, fallback=None, unreached=None):
        def run(args, ctx):
            try:
                utterance = render(args)
            except Exception as e:
                return ToolOutcome(False, f"Couldn't build that request: {e}")
            ok, text = core._run_registry_tool(expect, utterance, ctx.conversation, ctx.last_reply)
            if not ok and fallback:
                ok, text = core._run_registry_tool(fallback, utterance, ctx.conversation, ctx.last_reply)
            if not ok:
                return ToolOutcome(False, unreached(args) if unreached else text)
            return ToolOutcome(not A.looks_failed(text), text)
        specs.append(ToolSpec(name=name, description=description, parameters=schema(properties, tuple(required)), run=run,
                              examples=tuple(examples), mutating=mutating, core=core_tool, group=group, status=status))

    def direct_tool(name, group, description, properties, required, fn, examples=(), mutating=False, status="", core_tool=False):
        specs.append(ToolSpec(name=name, description=description, parameters=schema(properties, tuple(required)), run=fn,
                              examples=tuple(examples), mutating=mutating, core=core_tool, group=group, status=status))

    def with_connector(when: str) -> str:
        w = when.strip()
        return w if re.match(r"(?:for|on|at)\b", w, re.IGNORECASE) else f"for {w}"

    def cancel_reminder_sentence(which: str) -> str:
        w = which.strip().strip(".!?")
        if re.fullmatch(r"[0-9a-f]{8}", w, re.IGNORECASE):
            return f"cancel reminder {w}"
        if re.fullmatch(r"(?:it|that|this|that one|this one)", w, re.IGNORECASE):
            return f"cancel {w}"
        if re.search(r"\b(?:reminders?|timers?|alarms?)\b", w, re.IGNORECASE):
            return f"cancel the {w}"
        return f"cancel the {w} reminder"

    CAL_NOUNS = re.compile(r"(?:meeting|appointment|event|sync|call|review)$", re.IGNORECASE)

    # ---- always-on: conversation control and facts --------------------------------------------------------------------
    def _ask_user(args, ctx):
        return ToolOutcome(True, args["question"].strip(), ends_turn=True)

    direct_tool(
        "ask_user", "core",
        "Ask the user ONE short clarifying question and wait for the answer. Use it when a request is ambiguous, when "
        "more than one file/event/reminder could be meant, or when something you need (a time, a name, a destination) "
        "is missing. Never guess a target for something that deletes or changes things.",
        {"question": string("The single question to ask, in Ember's voice.")}, ["question"], _ask_user, core_tool=True)

    def _get_datetime(args, ctx):
        now = datetime.now().astimezone()
        return ToolOutcome(True, now.strftime("%A, %d %B %Y, %I:%M %p ") + (now.tzname() or "").strip())

    direct_tool(
        "get_datetime", "time", "Current local date, weekday and time. Use before working out relative dates like "
        "'next Friday' or 'in three weeks' when you need the actual date.", {}, [], _get_datetime,
        examples=("what day is it", "what's the date today", "what time is it"), core_tool=True)

    def _resolve_time(args, ctx):
        phrase = args["phrase"]
        dt, err = core.parse_natural_time(phrase)
        if dt is not None:
            return ToolOutcome(True, f"'{phrase}' means {dt.strftime('%A, %d %B %Y, %I:%M %p').replace(' 0', ' ')}")
        when = core.ember_life.find_when(phrase)
        if when is not None:
            return ToolOutcome(True, f"'{phrase}' means {when.label if hasattr(when, 'label') else when}")
        return ToolOutcome(False, err or f"I couldn't read '{phrase}' as a date or time.")

    direct_tool(
        "resolve_time", "time", "Turns a natural date/time phrase ('tomorrow 5pm', 'the 31st of January', 'next Monday') "
        "into an exact date and time, using the real clock. Use it to check a phrase before acting on it.",
        {"phrase": string("The date/time phrase exactly as the user said it.")}, ["phrase"], _resolve_time,
        examples=("what date is next friday", "how far is the 31st"))

    def _web_search(args, ctx):
        query = args["query"]
        result = core.ember_research.research(query, core.llm_client.web_search, cancel_check=ctx.cancel_check)
        evidence = result.evidence if result.relevant else []
        if not evidence:
            return ToolOutcome(False, "Web search returned nothing usable (no search key configured, the call failed, or the results were off-topic).")
        lines = [f"- {r['title']}: {r['content'][:300]} ({r['url']})" for r in evidence]
        return ToolOutcome(True, "Live search evidence:\n" + "\n".join(lines), grounded=True)

    direct_tool(
        "web_search", "web", "Searches the live web. Use for anything current or that may have changed — news, scores, race "
        "results and times, prices, who holds a position, recent releases — or any fact you are not sure of. Do not "
        "use it for chat, maths, or well-known timeless facts.",
        {"query": string("A short, specific search query.")}, ["query"], _web_search,
        examples=("who won the race", "what time is the IMSA race", "latest news on", "price of"),
        status="Searching for that, sir...")

    def _system_status(args, ctx):
        return ToolOutcome(True, core._build_status_report())

    direct_tool("system_status", "system", "Ember's own health: which model tiers are available, memory stats, active reminders.",
                {}, [], _system_status, examples=("how are you running", "status report", "are you online"))

    # ---- memory -------------------------------------------------------------------------------------------------------
    def _remember(args, ctx):
        fact = core._normalize_relative_dates(args["fact"].strip())
        out = core.memory.remember(fact, core.llm_client.embed)
        if out.get("warning"):
            print(f"[ember_agent] {out['warning']}")
        if out.get("stored") is False and out.get("reason"):
            return ToolOutcome(False, f"Not stored: {out['reason']}")
        return ToolOutcome(True, f"Stored in long-term memory: {fact}")

    direct_tool(
        "remember", "memory", "Stores a lasting fact or preference about the user in long-term memory. Only for things that "
        "stay true (name, home, studies, tastes, standing preferences) or that the user explicitly asked to remember. "
        "Dated plans belong in note_plan instead.",
        {"fact": string("The fact, as a short complete statement.")}, ["fact"], _remember,
        examples=("remember that I", "my favourite", "keep in mind that"), mutating=True)

    def _update_memory(args, ctx):
        out = core.memory.remember_or_update(core._normalize_relative_dates(args["statement"].strip()), core.llm_client.embed, memory_type="semantic")
        action = out.get("action")
        if action == "updated":
            return ToolOutcome(True, f"Updated: '{out['old_text']}' is now '{out['new_text']}'.")
        if action == "created":
            return ToolOutcome(True, f"No existing memory matched, so I saved this as new: {args['statement']}")
        if action == "duplicate":
            return ToolOutcome(True, "That is already exactly what is stored.")
        return ToolOutcome(False, f"Couldn't update that: {out.get('reason', 'unknown reason')}.")

    direct_tool(
        "update_memory", "memory", "Corrects or replaces something already in long-term memory with the new full statement "
        "('my sister lives in Pune now').",
        {"statement": string("The complete corrected statement.")}, ["statement"], _update_memory,
        examples=("update my", "actually it's now", "change my memory"), mutating=True)

    def _recall(args, ctx):
        recall = core.memory.recall(args["query"], core.llm_client.embed, n=6)
        if not recall.text:
            return ToolOutcome(False, f"Nothing about '{args['query']}' is stored in memory.")
        note = " (keyword match only — embeddings were unavailable)" if recall.degraded else ""
        return ToolOutcome(True, f"Stored memories about '{args['query']}'{note}:\n{recall.text}")

    direct_tool(
        "recall_memory", "memory", "Looks up what is stored in long-term memory about a topic. Use for any question about the "
        "user's own life, preferences, or earlier statements — never answer those from guesswork.",
        {"query": string("What to look up.")}, ["query"], _recall,
        examples=("what do you remember about", "do you know my", "where do I live", "what's my favourite"))

    registry_tool("forget_memory", "memory", "Deletes stored memories matching a topic (asks the user to confirm first).",
                  {"query": string("What to forget.")}, ["query"], lambda a: f"forget {a['query']}", "forget_memory",
                  examples=("forget that I", "delete that memory"))
    registry_tool("clear_memory", "memory", "Wipes ALL long-term memory (asks the user to confirm first). Only when they clearly ask for everything.",
                  {}, [], lambda a: "clear all my memories", "clear_memory", examples=("wipe your memory", "forget everything"))

    # ---- reminders & timers -------------------------------------------------------------------------------------------
    registry_tool(
        "create_reminder", "reminders", "Sets a reminder that fires at a time (spoken and shown). One-off or repeating.",
        {"message": string("What to remind about, e.g. 'call home'."),
         "when": string("When, in the user's own words: 'at 4pm', 'in 2 hours', 'tomorrow at 9am', 'on the 31st of January at 6pm'. Include the time of day if given."),
         "repeat": string("Optional repetition: 'every Sunday', 'daily', 'every weekday'.")},
        ["message", "when"],
        lambda a: "remind me " + (a["repeat"] + " " if a.get("repeat") else "") + a["when"] + " to " + a["message"],
        "create_reminder", examples=("remind me to call home at 4pm", "set a reminder for tomorrow", "don't let me forget"))
    registry_tool(
        "set_timer", "reminders", "Starts a countdown timer that rings by voice.",
        {"duration": string("Length, e.g. '10 minutes', '1 hour', '90 seconds'."), "label": string("Optional: what it is for.")},
        ["duration"], lambda a: f"set a timer for {a['duration']}" + (f" for {a['label']}" if a.get("label") else ""),
        "set_timer", examples=("set a timer for 10 minutes", "5 minute timer for the pasta"))
    registry_tool("list_reminders", "reminders", "Lists the active reminders and timers.", {}, [],
                  lambda a: "show my reminders", "list_reminders", mutating=False,
                  examples=("what reminders do I have", "show my timers", "any reminders today"))
    registry_tool(
        "cancel_reminder", "reminders", "Cancels ONE reminder or timer, identified by a few words of it, its time, its ID, or 'it' for the one just discussed.",
        {"which": string("A few words of the reminder, its time, or 'it'.")}, ["which"],
        lambda a: cancel_reminder_sentence(a["which"]), "cancel_reminder", examples=("cancel the call home reminder", "stop that timer", "delete the 4pm reminder"))
    registry_tool("cancel_all_reminders", "reminders", "Cancels EVERY active reminder and timer (asks the user to confirm first).", {}, [],
                  lambda a: "cancel all reminders", "cancel_all_reminders", examples=("clear all my reminders",))

    # ---- Google Calendar ---------------------------------------------------------------------------------------------
    registry_tool("check_calendar", "calendar", "Shows what is on the calendar (Google Calendar if connected, plus dated plans) for a day.",
                  {"day": string("The day in the user's words: 'today', 'tomorrow', 'friday', 'the 20th'. Default today.")}, [],
                  lambda a: f"what's on my calendar {a.get('day') or 'today'}", "check_calendar", mutating=False,
                  examples=("what's on my calendar", "am I free tomorrow", "what's my schedule"))
    registry_tool("add_calendar_event", "calendar", "Adds an event to the calendar (with a clock time it goes to Google Calendar if connected; with only a date it goes to the plans list).",
                  {"title": string("Event title, e.g. 'dentist'."), "when": string("When: 'tomorrow at 4pm', 'on the 31st of January'.")},
                  ["title", "when"], lambda a: f"schedule {a['title']} {with_connector(a['when'])}", "add_calendar_event",
                  fallback="note_life_event", examples=("schedule a dentist appointment", "add a meeting to my calendar", "put the review in my calendar"))
    registry_tool("cancel_calendar_event", "calendar", "Cancels a calendar event found by its title (asks the user to confirm first).",
                  {"title": string("Event title or a few words of it.")}, ["title"],
                  lambda a: f"cancel {a['title']}" + ("" if CAL_NOUNS.search(a["title"].strip()) else " meeting"),
                  "cancel_calendar_event", examples=("cancel the dentist appointment", "drop the team meeting"))
    registry_tool("reschedule_calendar_event", "calendar", "Moves a calendar event to a new time.",
                  {"title": string("Event title or a few words of it."), "new_time": string("New time: 'friday at 3pm', '6pm'.")},
                  ["title", "new_time"], lambda a: f"reschedule {a['title']} to {a['new_time']}", "reschedule_calendar_event",
                  examples=("move the meeting to friday", "push the dentist to 5pm"))

    # ---- dated plans & profile ---------------------------------------------------------------------------------------
    registry_tool("list_plans", "plans", "Lists upcoming dated plans (trips, exams, practicals, deadlines) with countdowns.",
                  {"filter": string("Optional kind: 'practicals', 'exams', 'trips'.")}, [],
                  lambda a: ("upcoming " + a["filter"]) if a.get("filter") else "what's coming up", "list_life_events", mutating=False,
                  examples=("what's coming up", "what plans do I have", "upcoming exams"))
    registry_tool("when_is_plan", "plans", "Answers when a stored plan is, and how many days remain.",
                  {"title": string("The plan, e.g. 'physics practical'.")}, ["title"],
                  lambda a: f"when is my {a['title']}?", "when_is_life_event", mutating=False,
                  unreached=lambda a: f"There is no stored plan matching '{a['title']}'.",
                  examples=("when is my exam", "how many days until my trip"))
    registry_tool("note_plan", "plans", "Saves a dated plan (trip, exam, practical, deadline, birthday ...) to the plans list.",
                  {"title": string("What it is."), "when": string("Date or range in the user's words: '3rd November', '25th to 29th of December'.")},
                  ["title", "when"], lambda a: f"add {a['title']} on {a['when']}", "note_life_event",
                  examples=("my exam is on", "I have a trip from", "note down my practical on"))
    registry_tool("remove_plan", "plans", "Removes a stored plan (asks the user to confirm first; refuses to guess between several).",
                  {"title": string("Which plan.")}, ["title"], lambda a: f"remove {a['title']} from my plans", "remove_life_event",
                  unreached=lambda a: f"There is no stored plan matching '{a['title']}', so nothing was removed.",
                  examples=("remove my trip from plans", "I'm not going to the practical any more"))
    registry_tool("move_plan", "plans", "Moves a stored plan to a new date.",
                  {"title": string("Which plan."), "when": string("The new date, in the user's words.")}, ["title", "when"],
                  lambda a: f"move my {a['title']} to {a['when']}", "move_life_event",
                  unreached=lambda a: f"There is no stored plan matching '{a['title']}' (or the new date couldn't be read), so nothing was moved.", examples=("push my trip to the 30th", "postpone the exam"))
    registry_tool("profile_add", "profile", "Adds a lasting fact to the always-on profile file (who the user is, what they study, standing details).",
                  {"fact": string("The fact.")}, ["fact"], lambda a: f"add to my profile: {a['fact']}", "profile_add",
                  examples=("add to my profile",))
    registry_tool("profile_show", "profile", "Shows the profile file.", {}, [], lambda a: "show my profile", "profile_show", mutating=False,
                  examples=("what's in my profile",))
    registry_tool("profile_remove", "profile", "Removes one line from the profile file (asks the user to confirm first).",
                  {"line": string("A few words of the line to remove.")}, ["line"], lambda a: f"remove {a['line']} from my profile", "profile_remove",
                  unreached=lambda a: f"Nothing in the profile matches '{a['line']}', so nothing was removed.")

    # ---- files & folders ---------------------------------------------------------------------------------------------
    registry_tool("open_file", "files", "Opens a file or folder, found by name, in its default app.",
                  {"name": string("File or folder name, or a few words of it, e.g. 'drivetrain pdf'.")}, ["name"],
                  lambda a: f"open the file {a['name']}", "open_file", examples=("open the shortlist spreadsheet", "open that file"))
    registry_tool("reveal_file", "files", "Shows a file or folder in File Explorer.",
                  {"name": string("File or folder name.")}, ["name"], lambda a: f"show {a['name']} in file explorer", "reveal_file",
                  mutating=False, examples=("show it in explorer", "where is that file"))
    registry_tool("move_file", "files", "Moves a file or folder, found by name, into another folder (found by name or full path).",
                  {"file": string("The file, by name or path."), "destination": string("The destination folder: 'documents', 'desktop', or a path.")},
                  ["file", "destination"], lambda a: f"move the file {a['file']} to {a['destination']}", "move_file",
                  examples=("move the pdf to documents", "put that in downloads"))
    registry_tool("rename_file", "files", "Renames a file or folder found by name.",
                  {"file": string("The file, by name or path."), "new_name": string("The new name.")}, ["file", "new_name"],
                  lambda a: f"rename the file {a['file']} to {a['new_name']}", "rename_file", examples=("rename it to final",))
    registry_tool("delete_file", "files", "Moves a file or folder, found by name, to Ember's trash (asks the user to confirm first, and can be undone).",
                  {"file": string("The file, by name or path.")}, ["file"], lambda a: f"delete the file {a['file']}", "delete_file",
                  examples=("delete the old spreadsheet", "get rid of that file", "trash it"))
    registry_tool("undo_file_op", "files", "Undoes the last file move, rename or delete.", {}, [], lambda a: "undo that", "undo_file_op",
                  examples=("undo that", "put it back"))
    registry_tool("read_file", "files", "Reads the text of a file in an allowed folder.", {"path": string("Full path.")}, ["path"],
                  lambda a: f"read the file {a['path']}", "read_file", mutating=False, examples=("read this file", "what does the file say"))
    registry_tool("list_directory", "files", "Lists the files in an allowed folder.", {"path": string("Folder path.")}, ["path"],
                  lambda a: f"list files in {a['path']}", "list_directory", mutating=False, examples=("what's in my downloads folder",))
    registry_tool("allow_path", "files", "Adds a folder to Ember's allowed list (asks the user to confirm first).", {"path": string("Folder path.")}, ["path"],
                  lambda a: f"allow access to {a['path']}", "allow_path")

    # ---- apps, screen, media, documents ---------------------------------------------------------------------------------
    registry_tool("launch_app", "apps", "Launches a desktop application by name.", {"app": string("Application name, e.g. 'notepad', 'chrome'.")}, ["app"],
                  lambda a: f"open {a['app']}", "launch_app", examples=("open notepad", "launch chrome", "start spotify"))
    registry_tool("play_spotify", "media", "Searches and plays a track or artist on Spotify.", {"query": string("Song / artist / playlist.")}, ["query"],
                  lambda a: f"play {a['query']} on spotify", "play_spotify", examples=("play something on spotify",))
    registry_tool("analyze_screen", "vision", "Captures the screen and describes what is on it.", {}, [], lambda a: "what's on my screen", "analyze_screen",
                  mutating=False, examples=("what's on my screen", "look at my screen", "what am I looking at"), status="Looking at your screen, sir...")
    registry_tool("analyze_document", "vision", "Reads/describes an image or document file at a path (OCR and vision).", {"path": string("Full path of the image or document.")}, ["path"],
                  lambda a: f"analyze the image at {a['path']}", "analyze_document", mutating=False, examples=("read this image", "what does this screenshot say"))
    registry_tool("export_pdf", "documents", "Exports Ember's last reply to a themed PDF.", {"filename": string("Optional file name without extension.")}, [],
                  lambda a: "export the last reply as a pdf" + (f" under filename {a['filename']}" if a.get("filename") else ""), "generate_pdf",
                  examples=("export that as a pdf", "save this as a pdf"))
    registry_tool("download_drive", "documents", "Downloads a file or folder from a Google Drive link.", {"link": string("The drive.google.com link.")}, ["link"],
                  lambda a: f"download {a['link']}", "download_drive", examples=("download this from drive",))

    # ---- the laptop ---------------------------------------------------------------------------------------------------------
    registry_tool("shutdown_laptop", "power", "Shuts the laptop down after a cancellable 30-second countdown (asks the user to confirm first). Only now or after a delay in minutes — not at a clock time.",
                  {"delay": string("Optional delay: '10 minutes', '1 hour'.")}, [],
                  lambda a: "shut down the laptop" + (f" in {a['delay']}" if a.get("delay") else ""), "shutdown_laptop",
                  examples=("shut down the laptop", "turn off the computer in 10 minutes"))
    registry_tool("cancel_shutdown", "power", "Cancels a pending laptop shutdown.", {}, [], lambda a: "cancel the shutdown", "cancel_shutdown",
                  examples=("cancel the shutdown", "don't shut down"))
    registry_tool("sleep_pc", "power", "Puts the PC to sleep (not a shutdown).", {}, [], lambda a: "lights out", "lights_out",
                  examples=("put the laptop to sleep", "lights out"))

    return A.Toolbox(specs, embed_fn=core.llm_client.embed)
