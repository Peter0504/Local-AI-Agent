"""Task decomposition (FR-203): one instruction -> ordered PARTS (Week 3; before: 1-4 goal states).

A part = ONE thing with a result the program can check, of a fixed type:
    send_file   a local file into a chat          the program does it all (adapter.send_file) - checked
    web_search  a web search                      the program opens the search page in a new tab - checked
    summarize   a summary of the results in front the program reads the page, the model writes the
                                                  summary (text only), the program saves + opens it - checked
    generic     anything else                     the model, step by step; goal = the state when done
Why parts instead of one flat list of goal states (measured, own tasks): "send a file, then search,
then open 2 links" became 4 goal states - the "open links" part did not fit in, and a file send moved
the plan over the search ("which state belongs to which part" was guessed from words). A part only ever
moves itself on. Related parts are an ORDER (a generic "open the results" part after a web_search),
not one part. One part per file and per chat: each is checked on its own.
Text only: no screenshot needed, so it is fast.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .parse import extract_json

# "Only if not done yet" phrasings (MAKE SURE). Measured: qwen3.5:4b called "如果还没在文件传输助手里
# 发过 X 就发一条，发过就不用了" DO IT NOW. These patterns decide first - visible, testable, the same
# every time; the model's must_act is only used when none of them matches.
_CONDITIONAL = [re.compile(p, re.I) for p in (
    r"如果.{0,30}(还没|没有|未|尚未|还未|没)",
    r"若.{0,30}(未|没)",
    r"确保|保证.{0,10}有",
    r"除非",
    r"(过|了|有|在)\s*(的话)?\s*[，,]?\s*(就|则)?\s*(不用|别|不要|无需|不必|不需要)",
    r"没有才|没.{0,6}才",
    r"\bif\b.{0,60}\b(not|n't|never)\b",
    r"\b(make sure|ensure|unless|only if|if not already|otherwise do nothing)\b",
)]


def looks_conditional(task: str) -> bool:
    """Does the instruction only ask for a STATE ("send it if not sent yet")?"""
    return any(p.search(task or "") for p in _CONDITIONAL)

PART_TYPES = ("send_file", "web_search", "summarize", "generic")
PROGRAM_TYPES = ("send_file", "web_search", "summarize")           # done by the program, no model step
MAX_PARTS = 8


@dataclass
class Part:
    type: str                 # one of PART_TYPES
    goal: str                 # shown in the plan: the state when this part is done
    app: str = ""             # the allowed app it happens in ("" = not known)
    chat: str = ""            # send_file
    file: str = ""            # send_file: the file to send; summarize: the .txt to write ("" = "<query> 总结.txt")
    again: bool = False       # send_file: send even if it is already in the chat
    engine: str = ""          # web_search: google / bing / baidu ("" = the configured default)
    query: str = ""           # web_search, summarize (the topic)

    @property
    def by_program(self) -> bool:
        return self.type in PROGRAM_TYPES

    def label(self) -> str:
        """One line for the console / log."""
        if self.type == "send_file":
            return f"[send_file] {self.file} -> {self.chat}" + (" (again)" if self.again else "") + "  - by the program"
        if self.type == "web_search":
            return f"[web_search] {self.engine or 'default'}: {self.query}  - by the program"
        if self.type == "summarize":
            return f"[summarize] {self.query} -> {self.file or '(default name)'}  - by the program"
        return self.goal + (f"  ({self.app})" if self.app else "")


_FIELDS = ("type", "goal", "app", "chat", "file", "again", "engine", "query")
PART_SCHEMA = {
    "type": "object",
    # must_act FIRST: decided before the parts are written (written after, a "send it" plan biased it)
    "properties": {
        "must_act": {"type": "boolean"},
        "parts": {"type": "array", "minItems": 1, "maxItems": MAX_PARTS, "items": {
            "type": "object",
            "properties": {"type": {"type": "string", "enum": list(PART_TYPES)}, "goal": {"type": "string"},
                           "app": {"type": "string"}, "chat": {"type": "string"}, "file": {"type": "string"},
                           "again": {"type": "boolean"}, "engine": {"type": "string"}, "query": {"type": "string"}},
            # every field always present: measured, a small model leaves optional fields out unpredictably
            "required": list(_FIELDS)}}},
    "required": ["must_act", "parts"],
}

# Examples: tasks unrelated to the test tasks (a model may copy an example), in Chinese; an app name
# that is not a placeholder (measured: "<app>" was copied as "<Chrome>").
PLAN_PROMPT = """Split this computer task into its PARTS, in order. A part is ONE thing whose result can be
checked. Part types:
- send_file: send a local file in a chat. chat = who, exactly as the task writes it; file = the file name,
  with its extension when the task says the type ("周报的word文件" -> "周报.docx", "Guide SOP的pdf" ->
  "Guide SOP.pdf"); again = true ONLY if the task says to send it even if it was sent before.
- web_search: search the web. query = the words to search; engine = "google", "bing" or "baidu" if the
  task names one, else "".
- summarize: summarize / 总结 / 归纳 the search results; always right after its web_search. query = the
  same words as that search; file = the file name if the task names one ("保存成 端午.txt" -> "端午.txt"),
  else "". The program writes the summary into a text file and opens it - no other part is needed for it.
- generic: anything else. goal = what the screen shows when this part is done (a state, not a click);
  app = the application it happens in, one of: {apps} - or "".
Rules:
- One part per file and per chat: "把 a.pdf 发给 A 和 B" = two send_file parts.
- A text message ("发送：下午开会", "发一条“明天交周报”") is generic, NOT send_file: send_file only sends a FILE.
- Opening search results is a generic part right after the web_search (app ""): its goal says how many
  results are open, e.g. "前两个搜索结果已在新标签页打开".
- No extra parts (no settings, no checking, no closing) unless the task asks for them.
- Fields a type does not use: "" (again: false). Write goal in the SAME LANGUAGE as the task.
must_act: true  = the task asks to DO it now, even if the result already exists ("发一次", "再保存",
                  "send it now" - most tasks);
          false = the task only asks for a STATE; if it is already so, nothing must be done
                  ("如果还没…就…", "确保…", "make sure…", "if not already…").

Examples:
task: 把 报价单.xlsx 发给李四，再用必应搜索 天气预报，打开第一个结果 -> {{"must_act": true, "parts": [
 {{"type": "send_file", "goal": "报价单.xlsx 已发给 李四", "app": "", "chat": "李四", "file": "报价单.xlsx", "again": false, "engine": "", "query": ""}},
 {{"type": "web_search", "goal": "天气预报 的搜索结果页已打开", "app": "", "chat": "", "file": "", "again": false, "engine": "bing", "query": "天气预报"}},
 {{"type": "generic", "goal": "第一个搜索结果已在新标签页打开", "app": "", "chat": "", "file": "", "again": false, "engine": "", "query": ""}}]}}
task: 用百度搜索端午节习俗，把搜索结果总结一下，保存成 端午.txt -> {{"must_act": true, "parts": [
 {{"type": "web_search", "goal": "端午节习俗 的搜索结果页已打开", "app": "", "chat": "", "file": "", "again": false, "engine": "baidu", "query": "端午节习俗"}},
 {{"type": "summarize", "goal": "端午节习俗 的搜索结果已总结并保存到 端午.txt", "app": "", "chat": "", "file": "端午.txt", "again": false, "engine": "", "query": "端午节习俗"}}]}}
task: 用画图画一个圆 -> {{"must_act": true, "parts": [
 {{"type": "generic", "goal": "画图的画布上有一个圆", "app": "画图", "chat": "", "file": "", "again": false, "engine": "", "query": ""}}]}}

Task: {task}

Reply with JSON only."""


def _part(obj) -> Part | None:
    """One part from the model's reply; a program part without what it needs becomes generic."""
    if not isinstance(obj, dict):
        return None
    get = lambda k: str(obj.get(k) or "").strip()                         # noqa: E731
    kind = get("type").lower()
    goal = get("goal")
    p = Part(kind if kind in PART_TYPES else "generic", goal, app=get("app"), chat=get("chat"),
             file=get("file"), again=obj.get("again") is True, engine=get("engine").lower(), query=get("query"))
    if p.type == "send_file" and not (p.file and p.chat):
        p.type = "generic"
    if p.type == "web_search" and not p.query:
        p.type = "generic"
    if not p.goal:
        p.goal = {"send_file": f"{p.file} 已发给 {p.chat}", "web_search": f"{p.query} 的搜索结果页已打开",
                  "summarize": f"{p.query} 的搜索结果已总结"}.get(p.type, "")
    return p if p.goal else None


def _expand(parts: list[Part]) -> list[Part]:
    """One part per chat: "A、B" in one send_file -> one part each (each is checked on its own)."""
    out = []
    for p in parts:
        chats = [c.strip() for c in re.split(r"[、，,;；]", p.chat) if c.strip()] if p.type == "send_file" else []
        if len(chats) > 1:
            out += [Part(**{**p.__dict__, "chat": c, "goal": f"{p.file} 已发给 {c}"}) for c in chats]
        else:
            out.append(p)
    return out[:MAX_PARTS]


def _link_summaries(parts: list[Part]) -> list[Part]:
    """A summarize part summarizes the search before it: no query -> that search's query;
    no search before it at all -> nothing to summarize by program, so generic."""
    last = ""
    for p in parts:
        if p.type == "web_search":
            last = p.query
        elif p.type == "summarize":
            p.query = p.query or last
            if not last:
                p.type = "generic"
            if not p.goal or p.goal == " 的搜索结果已总结":
                p.goal = f"{p.query} 的搜索结果已总结"
    return parts


_FILE_WORDS = re.compile(r"文件|附件|文档|图片|照片|表格|\b(?:file|attachment|document|pdf|docx?|xlsx?|pptx?)\b", re.I)
_EXTENSION = re.compile(r"\.[A-Za-z0-9]{1,5}$")


def _text_messages(parts: list[Part], task: str) -> list[Part]:
    """send_file sends a FILE. A text message planned as send_file -> generic (the model types it).
    Measured (accept A09-A11, 7 runs): "发过“明天交周报9265”就不用了" -> send_file '明天交周报 9265' ->
    "no file" - the message was never sent. A file has an extension, or the task says it is one
    ("文件传输助手" is a chat, not a file word)."""
    file_word = _FILE_WORDS.search((task or "").replace("文件传输助手", ""))
    for p in parts:
        if p.type == "send_file" and not _EXTENSION.search(p.file.strip()) and not file_word:
            p.type, p.file = "generic", ""
    return parts


# words in a task that ask for a file type: an extension the task does not ask for is the planner's guess
_TYPE_WORDS = {"doc": r"word|docx?", "docx": r"word|docx?", "xls": r"excel|xlsx?|表格", "xlsx": r"excel|xlsx?|表格",
               "ppt": r"ppt|pptx?|powerpoint|幻灯片", "pptx": r"ppt|pptx?|powerpoint|幻灯片", "csv": r"csv",
               "pdf": r"pdf", "txt": r"txt|文本|记事本|notepad", "md": r"markdown|\bmd\b"}
_NAME_EXT = re.compile(r"([^\s'\"“”‘’「」《》<>|:*?/\\，。、；：]+)\.([A-Za-z][A-Za-z0-9]{0,4})(?![A-Za-z0-9])")
_NOTEPAD = re.compile(r"记事本|notepad", re.I)


def _invented_extensions(parts: list[Part], task: str) -> list[Part]:
    """A file name the task gives WITHOUT a type keeps none the planner made up. Measured (accept A20,
    3/3): "用记事本……保存到这个文件夹里，文件名叫目录" -> file '目录.docx' (Notepad writes .txt; the check
    wanted 目录.txt). Written with 记事本 -> '.txt'; otherwise the name is left without an extension."""
    def fix(text: str) -> str:
        def one(m):
            stem, ext = m.group(1), m.group(2)
            if m.group(0) in task or stem not in task:          # the task's own name, or not a task name
                return m.group(0)
            if re.search(_TYPE_WORDS.get(ext.lower(), re.escape(ext)), task, re.I) and ext.lower() != "txt":
                return m.group(0)                               # the task asks for this type
            return stem + ".txt" if _NOTEPAD.search(task) else stem
        return _NAME_EXT.sub(one, text or "")

    for p in parts:
        if p.type in ("generic", "summarize"):
            p.goal, p.file = fix(p.goal), fix(p.file)
    return parts


def plan_parts(vlm, task: str, apps: list[str]) -> tuple[list[Part], bool, str | None]:
    """(parts, must_act, error). must_act: must the action happen in THIS run (True, the default) or is
    an already-reached state enough (False)? On any failure: the task itself as ONE generic part,
    must_act True (the safe reading: an old result never passes as new work); `error` says why.
    A reply in the older form {"subtasks": [goal states]} is read as generic parts."""
    fallback = [Part("generic", task)]
    try:
        r = vlm.ask(PLAN_PROMPT.format(task=task, apps=", ".join(apps) or "(none)"), schema=PART_SCHEMA)
    except Exception as e:  # noqa: BLE001  planning must never stop the agent
        return fallback, not looks_conditional(task), f"{type(e).__name__}: {e}"
    obj = extract_json(r.text)
    raw = obj.get("parts") if isinstance(obj, dict) else None
    if raw is None and isinstance(obj, dict) and isinstance(obj.get("subtasks"), list):
        raw = [{"type": "generic", "goal": s} for s in obj["subtasks"] if isinstance(s, str)]
    if not isinstance(raw, list):
        return fallback, not looks_conditional(task), f"no parts in reply: {r.text.strip()[:120]!r}"
    # a conditional phrasing decides (rule); otherwise the model - and only an explicit false = "state"
    must_act = False if looks_conditional(task) else obj.get("must_act") is not False
    parts = _invented_extensions(_text_messages(_link_summaries(_expand([p for p in (_part(x) for x in raw) if p])), task), task)
    return (parts, must_act, None) if parts else (fallback, not looks_conditional(task), "empty plan")
